"""FR-306: structured-output auto-repair — schema validation failure feeds
the errors back to the model and retries, up to max_repair_attempts times.
"""
import pytest

from app import engine
from app.providers import Gateway

SCHEMA = {
    "type": "object",
    "required": ["verdict", "score"],
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


class ScriptedProvider:
    """Returns canned replies in order; repeats the last one forever."""
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []
        self.calls = 0

    def chat(self, messages, model, temperature=0.2):
        self.seen.append(list(messages))
        self.calls += 1
        idx = min(self.calls - 1, len(self.replies) - 1)
        return {"text": self.replies[idx], "confidence": 0.9,
                "prompt_tokens": 10, "completion_tokens": 5}


def _gateway(replies):
    gw = Gateway(cache_enabled=False)
    gw.mock = ScriptedProvider(replies)
    return gw


def _msgs(text="Extract the verdict."):
    return [{"role": "user", "content": text}]


def test_valid_first_try_no_repair():
    gw = _gateway(['{"verdict": "pass", "score": 0.8}'])
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA)
    assert res["valid"] is True
    assert res["data"] == {"verdict": "pass", "score": 0.8}
    assert res["attempts"] == 1 and res["repair_attempts"] == 0
    assert res["errors"] == []
    assert gw.mock.calls == 1


def test_missing_field_repaired_on_second_attempt():
    gw = _gateway(['{"verdict": "pass"}',
                   '{"verdict": "pass", "score": 0.8}'])
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA)
    assert res["valid"] is True
    assert res["data"] == {"verdict": "pass", "score": 0.8}
    assert res["attempts"] == 2 and res["repair_attempts"] == 1
    # The repair round must carry the validation error and the bad output.
    repair_user = gw.mock.seen[1][-1]
    assert repair_user["role"] == "user"
    assert "required property missing" in repair_user["content"]
    assert "score" in repair_user["content"]
    assert gw.mock.seen[1][-2]["content"] == '{"verdict": "pass"}'
    # Usage/cost are summed across both attempts.
    assert res["usage"]["total_tokens"] == 30
    assert res["cost"] > 0


def test_malformed_json_repaired():
    gw = _gateway(['not json at all',
                   '```json\n{"verdict": "fail", "score": 0.2}\n```'])
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA)
    assert res["valid"] is True
    assert res["data"] == {"verdict": "fail", "score": 0.2}
    assert res["attempts"] == 2
    assert "not valid JSON" in gw.mock.seen[1][-1]["content"]


def test_type_error_repaired():
    gw = _gateway(['{"verdict": "pass", "score": "high"}',
                   '{"verdict": "pass", "score": 0.9}'])
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA)
    assert res["valid"] is True
    assert res["data"]["score"] == 0.9
    assert "expected number" in gw.mock.seen[1][-1]["content"]


def test_exhausted_repairs_reports_invalid_not_raise():
    gw = _gateway(['{"verdict": "pass"}'])  # always missing score
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA)
    assert res["valid"] is False
    assert res["data"] == {"verdict": "pass"}
    assert res["attempts"] == 4  # 1 initial + 3 repairs (default)
    assert res["repair_attempts"] == 3
    assert res["errors"] and "score" in res["errors"][0]


def test_max_repair_attempts_zero_means_single_shot():
    gw = _gateway(['{"verdict": "pass"}',
                   '{"verdict": "pass", "score": 0.8}'])
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA,
                             max_repair_attempts=0)
    assert res["valid"] is False
    assert res["attempts"] == 1
    assert gw.mock.calls == 1


def test_max_repair_attempts_one():
    gw = _gateway(['{"verdict": "pass"}',
                   '{"verdict": "pass"}',
                   '{"verdict": "pass", "score": 0.8}'])
    res = gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA,
                             max_repair_attempts=1)
    assert res["valid"] is False
    assert res["attempts"] == 2
    assert gw.mock.calls == 2


def test_empty_schema_rejected():
    gw = _gateway(['{}'])
    with pytest.raises(ValueError, match="non-empty JSON Schema"):
        gw.chat_structured("t1", _msgs(), "mock-1", {})


def test_schema_is_sent_to_provider():
    gw = _gateway(['{"verdict": "pass", "score": 0.5}'])
    gw.chat_structured("t1", _msgs(), "mock-1", SCHEMA)
    first_call = gw.mock.seen[0]
    system = first_call[-1]
    assert system["role"] == "system"
    assert '"verdict"' in system["content"]
    assert "JSON only" in system["content"]


# ------------------------------------------------------- engine integration --

STRUCTURED_GRAPH = {
    "nodes": [
        {"id": "start", "type": "start"},
        {"id": "llm", "type": "llm",
         "config": {"model": "mock-1", "prompt": "Extract the verdict.",
                    "output_schema": SCHEMA}},
        {"id": "end", "type": "end", "config": {"output": "done"}},
    ],
    "edges": [
        {"from": "start", "to": "llm"},
        {"from": "llm", "to": "end"},
    ],
}


def test_engine_llm_node_structured_output_repaired(monkeypatch):
    from app import agents as agents_mod
    gw = _gateway(['{"verdict": "pass"}',
                   '{"verdict": "pass", "score": 0.8}'])
    monkeypatch.setattr(engine, "_gateway", gw)
    agent = agents_mod.create_agent("tenant_a", "structured-agent")
    agents_mod.save_draft("tenant_a", agent["id"], STRUCTURED_GRAPH)
    agents_mod.publish("tenant_a", agent["id"])
    run = engine.create_run("tenant_a", agent["id"], {})
    run = engine.execute_run(run["id"])
    assert run["status"] == "completed"
    trace = engine.get_trace("tenant_a", run["id"])
    llm_exec = next(e for e in trace["node_executions"]
                    if e["node_id"] == "llm")
    out = llm_exec["output"]
    assert out["structured_valid"] is True
    assert out["structured"] == {"verdict": "pass", "score": 0.8}
    assert out["repair_attempts"] == 1
    assert out["validation_errors"] == []


def test_engine_llm_node_structured_output_gives_up(monkeypatch):
    """Real mock provider never returns JSON: the node must still complete
    the run (valid=False) instead of failing it."""
    from app import agents as agents_mod
    monkeypatch.setattr(engine, "_gateway", None)
    engine.reset_gateway()
    agent = agents_mod.create_agent("tenant_a", "structured-fail-agent")
    agents_mod.save_draft("tenant_a", agent["id"], STRUCTURED_GRAPH)
    agents_mod.publish("tenant_a", agent["id"])
    run = engine.create_run("tenant_a", agent["id"], {})
    run = engine.execute_run(run["id"])
    assert run["status"] == "completed"
    trace = engine.get_trace("tenant_a", run["id"])
    llm_exec = next(e for e in trace["node_executions"]
                    if e["node_id"] == "llm")
    out = llm_exec["output"]
    assert out["structured_valid"] is False
    assert out["structured"] is None
    assert out["repair_attempts"] == 3
    assert out["validation_errors"]


def test_graph_validation_rejects_bad_output_schema():
    from app.graph import validate_graph
    bad = {"nodes": [
        {"id": "start", "type": "start"},
        {"id": "llm", "type": "llm",
         "config": {"model": "mock-1", "prompt": "x",
                    "output_schema": "not-an-object"}},
        {"id": "end", "type": "end"},
    ], "edges": [{"from": "start", "to": "llm"},
                 {"from": "llm", "to": "end"}]}
    errors = validate_graph(bad)
    assert any("output_schema" in e for e in errors)
    bad_mra = {"nodes": [
        {"id": "start", "type": "start"},
        {"id": "llm", "type": "llm",
         "config": {"model": "mock-1", "prompt": "x",
                    "output_schema": SCHEMA, "max_repair_attempts": -1}},
        {"id": "end", "type": "end"},
    ], "edges": [{"from": "start", "to": "llm"},
                 {"from": "llm", "to": "end"}]}
    errors = validate_graph(bad_mra)
    assert any("max_repair_attempts" in e for e in errors)
    assert validate_graph(STRUCTURED_GRAPH) == []
