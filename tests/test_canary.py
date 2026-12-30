"""FR-308 model canary: llm nodes declare canary={model, percent}, a
deterministic tenant+run hash routes that percent of runs to the canary
model, the route is marked in the trace (node output + event), invalid
percent / unknown canary model / canary missing required_tags are
refused at publish, and declaring no canary keeps the old behaviour.
"""
import math

import pytest

from app import agents as agents_mod
from app import canary, db, engine
from app.graph import GraphValidationError, validate_graph

T = "tenant_a"


def _graph(canary_cfg="ABSENT", model="mock-1", required_tags="ABSENT",
           extra_cfg=None):
    cfg = {"model": model, "prompt": "Say hi"}
    if canary_cfg != "ABSENT":
        cfg["canary"] = canary_cfg
    if required_tags != "ABSENT":
        cfg["required_tags"] = required_tags
    if extra_cfg:
        cfg.update(extra_cfg)
    return {
        "nodes": [
            {"id": "start", "type": "start", "config": {}},
            {"id": "llm", "type": "llm", "config": cfg},
            {"id": "end", "type": "end", "config": {}},
        ],
        "edges": [{"from": "start", "to": "llm"},
                  {"from": "llm", "to": "end"}],
    }


def _publish(name, graph):
    agent = agents_mod.create_agent(T, name)
    agents_mod.save_draft(T, agent["id"], graph)
    agents_mod.publish(T, agent["id"])
    return agent["id"]


def _run_llm_output(name, graph):
    agent_id = _publish(name, graph)
    run = engine.create_run(T, agent_id, {})
    run = engine.execute_run(run["id"])
    assert run["status"] == "completed", run
    trace = engine.get_trace(T, run["id"])
    llm = next(e for e in trace["node_executions"]
               if e["node_id"] == "llm")
    return run, trace, llm["output"]


# -- validation ---------------------------------------------------------------

def test_validate_canary_shapes():
    assert canary.validate_canary(None) == []
    assert canary.validate_canary({"model": "gpt-4o", "percent": 10}) == []
    assert canary.validate_canary({"model": "gpt-4o", "percent": 2.5}) == []
    assert "must be an object" in canary.validate_canary("gpt-4o")[0]
    assert "unknown key" in canary.validate_canary(
        {"model": "gpt-4o", "percnet": 10})[0]
    assert "non-empty" in canary.validate_canary({"percent": 10})[0]
    assert "not a registered model" in canary.validate_canary(
        {"model": "no-such-model", "percent": 10})[0]
    for bad in (-1, 100.5, "10", True, math.nan, math.inf, None):
        errors = canary.validate_canary({"model": "gpt-4o", "percent": bad})
        assert any("percent must be a number between 0 and 100" in e
                   for e in errors), bad


def test_percent_out_of_range_and_unknown_model_block_publish():
    for name, cfg in (("canary-pct", {"model": "gpt-4o", "percent": 101}),
                      ("canary-unknown", {"model": "nope", "percent": 10})):
        spec = _graph(cfg)
        assert validate_graph(spec), cfg
        agent = agents_mod.create_agent(T, name)
        agents_mod.save_draft(T, agent["id"], spec)
        with pytest.raises(GraphValidationError):
            agents_mod.publish(T, agent["id"])
        row = db.q1("SELECT COUNT(*) AS n FROM agent_versions"
                    " WHERE agent_id=?", (agent["id"],))
        assert row["n"] == 0  # blocked publish creates no version


def test_env_override_registers_custom_canary_model(monkeypatch):
    monkeypatch.setenv("EAAP_MODEL_TAGS", '{"house-model": ["json"]}')
    assert validate_graph(
        _graph({"model": "house-model", "percent": 5})) == []


def test_canary_missing_required_tags_blocks_publish():
    # Primary carries vision, canary does not: 10% of runs would lose
    # the capability, so publishing is refused naming the canary.
    spec = _graph({"model": "mock-1", "percent": 10}, model="gpt-4o",
                  required_tags=["vision"])
    errors = validate_graph(spec)
    assert len(errors) == 1
    assert "canary model 'mock-1' is missing" in errors[0]
    assert "vision" in errors[0]
    agent = agents_mod.create_agent(T, "canary-tags")
    agents_mod.save_draft(T, agent["id"], spec)
    with pytest.raises(GraphValidationError, match="canary"):
        agents_mod.publish(T, agent["id"])
    # A canary that carries the tag publishes fine.
    assert validate_graph(
        _graph({"model": "gpt-4o-mini", "percent": 10}, model="gpt-4o",
               required_tags=["vision"])) == []


# -- deterministic routing ------------------------------------------------------

def test_zero_percent_never_and_hundred_always():
    for i in range(500):
        run_id = f"run_{i}"
        r0 = canary.route(T, run_id, "mock-1",
                          {"model": "gpt-4o", "percent": 0})
        assert r0["route"] == "primary"
        assert r0["selected_model"] == "mock-1"
        r100 = canary.route(T, run_id, "mock-1",
                            {"model": "gpt-4o", "percent": 100})
        assert r100["route"] == "canary"
        assert r100["selected_model"] == "gpt-4o"


def test_route_is_deterministic_per_tenant_and_run():
    cfg = {"model": "gpt-4o", "percent": 50}
    first = canary.route(T, "run_stable", "mock-1", cfg)
    for _ in range(20):
        assert canary.route(T, "run_stable", "mock-1", cfg) == first
    assert 0 <= first["bucket"] < 10000
    # Tenant is part of the hash: buckets differ across tenants in
    # general (not correlated by run id alone).
    same = sum(canary.bucket_for(T, f"run_{i}")
               == canary.bucket_for("tenant_b", f"run_{i}")
               for i in range(200))
    assert same < 20


def test_middle_percent_distribution_roughly_hits():
    cfg = {"model": "gpt-4o", "percent": 25}
    hits = sum(canary.route(T, f"run_{i}", "mock-1", cfg)["route"]
               == "canary" for i in range(4000))
    assert 0.20 < hits / 4000 < 0.30
    # Fractional percents resolve at 0.01 granularity.
    cfg = {"model": "gpt-4o", "percent": 2.5}
    for i in range(500):
        r = canary.route(T, f"run_{i}", "mock-1", cfg)
        assert (r["route"] == "canary") == (r["bucket"] < 250)


def test_no_canary_route_is_primary():
    r = canary.route(T, "run_x", "mock-1", None)
    assert r["route"] == "primary"
    assert r["selected_model"] == "mock-1"
    assert r["canary_model"] is None and r["percent"] is None
    with pytest.raises(ValueError, match="percent"):
        canary.route(T, "run_x", "mock-1",
                     {"model": "gpt-4o", "percent": 999})


# -- engine / trace -------------------------------------------------------------

def test_run_at_100_percent_takes_canary_and_marks_trace():
    # Canary mock-fail always raises in the mock provider, so the
    # gateway fallback serves mock-1: selected_model records the
    # canary decision, model records what actually served.
    run, trace, output = _run_llm_output(
        "canary-100", _graph({"model": "mock-fail", "percent": 100}))
    assert output["canary"]["route"] == "canary"
    assert output["canary"]["selected_model"] == "mock-fail"
    assert output["canary"]["primary_model"] == "mock-1"
    assert output["canary"]["percent"] == 100
    assert output["model"] == "mock-1" and output["fallback_used"] is True
    events = [e for e in trace["events"]
              if e["type"] == "llm.canary_routed"]
    assert len(events) == 1
    assert events[0]["payload"]["node_id"] == "llm"
    assert events[0]["payload"]["route"] == "canary"
    assert events[0]["payload"]["bucket"] == output["canary"]["bucket"]


def test_run_at_0_percent_stays_primary_and_marks_trace():
    run, trace, output = _run_llm_output(
        "canary-0", _graph({"model": "mock-fail", "percent": 0}))
    assert output["canary"]["route"] == "primary"
    assert output["canary"]["selected_model"] == "mock-1"
    assert output["model"] == "mock-1"
    assert output["fallback_used"] is False
    events = [e for e in trace["events"]
              if e["type"] == "llm.canary_routed"]
    assert len(events) == 1
    assert events[0]["payload"]["route"] == "primary"


def test_no_canary_behaviour_unchanged():
    run, trace, output = _run_llm_output("canary-none", _graph())
    assert "canary" not in output
    assert output["model"] == "mock-1"
    assert not [e for e in trace["events"]
                if e["type"] == "llm.canary_routed"]


def test_canary_applies_to_structured_output_path():
    schema = {"type": "object", "properties": {"a": {"type": "string"}},
              "required": ["a"]}
    run, trace, output = _run_llm_output(
        "canary-structured",
        _graph({"model": "mock-fail", "percent": 100},
               extra_cfg={"output_schema": schema}))
    assert output["canary"]["route"] == "canary"
    assert output["canary"]["selected_model"] == "mock-fail"
    assert "structured_valid" in output
