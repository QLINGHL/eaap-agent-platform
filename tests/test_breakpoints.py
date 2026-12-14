"""FR-105 debug breakpoints: create_run(breakpoints=[...]) parks the run
in waiting_approval BEFORE the named node executes; resume_run lets that
arrival through. No breakpoints = behaviour unchanged; unknown node ids
are rejected at creation."""
import pytest
from conftest import wait_for_run

from app import agents as agents_mod
from app import db, engine

T = "tenant_a"

CHAIN_GRAPH = {
    "nodes": [
        {"id": "start", "type": "start"},
        {"id": "a", "type": "variable_assign",
         "config": {"assignments": {"x": "= 41"}}},
        {"id": "b", "type": "variable_assign",
         "config": {"assignments": {"y": "= vars.x + 1"}}},
        {"id": "end", "type": "end",
         "config": {"output": {"y": "{{vars.y}}"}}},
    ],
    "edges": [
        {"from": "start", "to": "a"}, {"from": "a", "to": "b"},
        {"from": "b", "to": "end"},
    ],
}

LOOP_GRAPH = {
    "nodes": [
        {"id": "start", "type": "start"},
        {"id": "init", "type": "variable_assign",
         "config": {"assignments": {"counter": "= 0"}}},
        {"id": "loop", "type": "loop",
         "config": {"condition": "vars.counter < 3", "max_iterations": 10}},
        {"id": "inc", "type": "variable_assign",
         "config": {"assignments": {"counter": "= vars.counter + 1"}}},
        {"id": "end", "type": "end",
         "config": {"output": {"counter": "{{vars.counter}}"}}},
    ],
    "edges": [
        {"from": "start", "to": "init"}, {"from": "init", "to": "loop"},
        {"from": "loop", "to": "inc", "when": "loop"},
        {"from": "inc", "to": "loop"},
        {"from": "loop", "to": "end", "when": "exit"},
    ],
}


def _publish(name: str, graph: dict) -> str:
    agent = agents_mod.create_agent(T, name)
    agents_mod.save_draft(T, agent["id"], graph)
    agents_mod.publish(T, agent["id"])
    return agent["id"]


def _executed(run_id: str) -> list[str]:
    trace = engine.get_trace(T, run_id)
    return [e["node_id"] for e in trace["node_executions"]]


def test_breakpoint_pauses_before_node_then_resume_completes():
    agent_id = _publish("bp-basic", CHAIN_GRAPH)
    run = engine.create_run(T, agent_id, {}, breakpoints=["b"])
    assert run["breakpoints"] == ["b"]
    run = engine.execute_run(run["id"])
    assert run["status"] == "waiting_approval"
    # Paused BEFORE b: a ran, b and end did not.
    assert _executed(run["id"]) == ["start", "a"]
    trace = engine.get_trace(T, run["id"])
    hits = [e for e in trace["events"] if e["type"] == "breakpoint.hit"]
    assert len(hits) == 1
    assert hits[0]["payload"] == {"node_id": "b",
                                  "node_type": "variable_assign"}
    assert trace["checkpoints"] >= 1
    # No approval is involved: resume continues straight through b.
    assert db.q1("SELECT * FROM approvals WHERE run_id=?",
                 (run["id"],)) is None
    run = engine.resume_run(T, run["id"], sync=True)
    assert run["status"] == "completed"
    assert run["output"] == {"y": 42}
    assert _executed(run["id"]) == ["start", "a", "b", "end"]


def test_no_breakpoints_behaviour_unchanged():
    agent_id = _publish("bp-none", CHAIN_GRAPH)
    run = engine.create_run(T, agent_id, {})
    assert run["breakpoints"] == []
    run = engine.execute_run(run["id"])
    assert run["status"] == "completed"
    assert run["output"] == {"y": 42}
    trace = engine.get_trace(T, run["id"])
    assert not [e for e in trace["events"] if e["type"] == "breakpoint.hit"]


def test_unknown_breakpoint_node_rejected_and_no_run_created():
    agent_id = _publish("bp-unknown", CHAIN_GRAPH)
    before = db.q1("SELECT COUNT(*) AS n FROM runs WHERE agent_id=?",
                   (agent_id,))["n"]
    with pytest.raises(ValueError, match="unknown breakpoint"):
        engine.create_run(T, agent_id, {}, breakpoints=["b", "nope"])
    after = db.q1("SELECT COUNT(*) AS n FROM runs WHERE agent_id=?",
                  (agent_id,))["n"]
    assert after == before


def test_breakpoints_must_be_list_of_node_ids():
    agent_id = _publish("bp-type", CHAIN_GRAPH)
    with pytest.raises(ValueError, match="list of node ids"):
        engine.create_run(T, agent_id, {}, breakpoints="b")
    with pytest.raises(ValueError, match="list of node ids"):
        engine.create_run(T, agent_id, {}, breakpoints=[42])


def test_multiple_breakpoints_pause_in_order():
    agent_id = _publish("bp-multi", CHAIN_GRAPH)
    # Duplicates are de-duplicated, order preserved.
    run = engine.create_run(T, agent_id, {}, breakpoints=["a", "b", "a"])
    assert run["breakpoints"] == ["a", "b"]
    run = engine.execute_run(run["id"])
    assert run["status"] == "waiting_approval"
    assert _executed(run["id"]) == ["start"]
    run = engine.resume_run(T, run["id"], sync=True)
    assert run["status"] == "waiting_approval"
    assert _executed(run["id"]) == ["start", "a"]
    run = engine.resume_run(T, run["id"], sync=True)
    assert run["status"] == "completed"
    assert run["output"] == {"y": 42}


def test_breakpoint_in_loop_pauses_on_every_visit():
    agent_id = _publish("bp-loop", LOOP_GRAPH)
    run = engine.create_run(T, agent_id, {}, breakpoints=["inc"])
    pauses = 0
    run = engine.execute_run(run["id"])
    while run["status"] == "waiting_approval":
        pauses += 1
        assert pauses <= 3
        run = engine.resume_run(T, run["id"], sync=True)
    assert run["status"] == "completed"
    assert run["output"] == {"counter": 3}
    assert pauses == 3  # one pause per loop iteration, none skipped


def test_breakpoint_on_end_pauses_before_completion():
    agent_id = _publish("bp-end", CHAIN_GRAPH)
    run = engine.create_run(T, agent_id, {}, breakpoints=["end"])
    run = engine.execute_run(run["id"])
    assert run["status"] == "waiting_approval"
    assert _executed(run["id"]) == ["start", "a", "b"]
    run = engine.resume_run(T, run["id"], sync=True)
    assert run["status"] == "completed"
    assert run["output"] == {"y": 42}


def test_breakpoints_over_api(client, headers_a):
    r = client.post("/v1/agents", json={"name": "bp-api"}, headers=headers_a)
    agent_id = r.json()["id"]
    client.put(f"/v1/agents/{agent_id}/draft", json={"graph": CHAIN_GRAPH},
               headers=headers_a)
    client.post(f"/v1/agents/{agent_id}/publish", json={},
                headers=headers_a)

    # Unknown node id is rejected with 400, no run started.
    r = client.post(f"/v1/agents/{agent_id}/runs",
                    json={"input": {}, "breakpoints": ["ghost"]},
                    headers=headers_a)
    assert r.status_code == 400
    assert "unknown breakpoint" in r.text

    r = client.post(f"/v1/agents/{agent_id}/runs",
                    json={"input": {}, "breakpoints": ["b"]},
                    headers=headers_a)
    assert r.status_code == 200
    run = wait_for_run(client, r.json()["id"], headers_a)
    assert run["status"] == "waiting_approval"
    assert run["breakpoints"] == ["b"]

    r = client.post(f"/v1/runs/{run['id']}/resume", headers=headers_a)
    assert r.status_code == 200
    run = wait_for_run(client, run["id"], headers_a)
    assert run["status"] == "completed"
    assert run["output"] == {"y": 42}
