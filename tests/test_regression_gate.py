"""FR-906 regression gate: publish is blocked when the candidate eval run
regresses against the baseline, and passes through unchanged without a gate.
"""
import pytest

from app import agents as agents_mod
from app import db, evals
from test_tools_evals import QA_GRAPH, QA_GRAPH_V2_NO_SOURCES, _eval_setup

T = "tenant_a"


def _versions(agent_id: str) -> int:
    row = db.q1("SELECT COUNT(*) AS n FROM agent_versions WHERE agent_id=?",
                (agent_id,))
    return row["n"]


def _regressed_pair():
    """v1 (with retrieval) passes 2/2; v2 (no retrieval) passes 0/2."""
    agent_id, v1_id, ds_id = _eval_setup()
    ev1 = evals.run_eval(T, ds_id, agent_id, v1_id)
    assert ev1["metrics"]["pass_rate"] == 1.0
    agents_mod.save_draft(T, agent_id, QA_GRAPH_V2_NO_SOURCES)
    v2 = agents_mod.publish(T, agent_id, "v2 without retrieval")
    ev2 = evals.run_eval(T, ds_id, agent_id, v2["version_id"])
    assert ev2["metrics"]["pass_rate"] == 0.0
    return agent_id, ev1["id"], ev2["id"]


def test_gate_blocks_big_drop_and_writes_audit():
    agent_id, ev1, ev2 = _regressed_pair()
    agents_mod.save_draft(T, agent_id, QA_GRAPH_V2_NO_SOURCES)
    before = _versions(agent_id)
    with pytest.raises(agents_mod.RegressionGateError) as exc:
        agents_mod.publish(T, agent_id, "v3 gated",
                           gate={"baseline_eval_id": ev1,
                                 "candidate_eval_id": ev2})
    assert "pass_rate dropped" in str(exc.value)
    assert exc.value.comparison["delta"]["pass_rate"] == -1.0
    assert _versions(agent_id) == before  # no version created
    rows = db.q("SELECT * FROM audit_logs WHERE action='agent.publish_blocked'"
                " AND resource=?", (f"agent:{agent_id}",))
    assert len(rows) == 1


def test_gate_blocks_case_flip_even_within_threshold():
    agent_id, ev1, ev2 = _regressed_pair()
    agents_mod.save_draft(T, agent_id, QA_GRAPH_V2_NO_SOURCES)
    # A 1.0 threshold would allow any pass-rate drop — but a previously
    # passing case flipping to fail still blocks the publish.
    with pytest.raises(agents_mod.RegressionGateError) as exc:
        agents_mod.publish(T, agent_id, "v3 gated",
                           gate={"baseline_eval_id": ev1,
                                 "candidate_eval_id": ev2,
                                 "max_pass_rate_drop": 1.0})
    assert "now fail" in str(exc.value)


def test_gate_allows_drop_within_threshold_without_flips():
    agent_id, v1_id, ds_id = _eval_setup()
    ev1 = evals.run_eval(T, ds_id, agent_id, v1_id)
    assert ev1["metrics"]["pass_rate"] == 1.0
    # Candidate eval on a wider dataset: same 2 cases still pass, 2 new
    # cases fail -> pass rate drops 1.0 -> 0.5 with no pass-to-fail flips.
    ds4 = evals.create_dataset(T, "eval-wider", [
        {"input": {"question": "How many days to pay an invoice?"},
         "expected": "30 days"},
        {"input": {"question": "When must invoices be paid?"},
         "expected": "30 days"},
        {"input": {"question": "What is the capital of France?"},
         "expected": "banana"},
        {"input": {"question": "What colour is the sky?"},
         "expected": "purple elephant"},
    ])
    ev_wide = evals.run_eval(T, ds4["id"], agent_id, v1_id)
    assert ev_wide["metrics"]["pass_rate"] == 0.5
    agents_mod.save_draft(T, agent_id, QA_GRAPH)
    # Default threshold (0.05) blocks a 0.5 drop.
    with pytest.raises(agents_mod.RegressionGateError):
        agents_mod.publish(T, agent_id, "v2 gated",
                           gate={"baseline_eval_id": ev1["id"],
                                 "candidate_eval_id": ev_wide["id"]})
    # A 0.6 threshold allows it: no previously passing case regressed.
    out = agents_mod.publish(T, agent_id, "v2 gated",
                             gate={"baseline_eval_id": ev1["id"],
                                   "candidate_eval_id": ev_wide["id"],
                                   "max_pass_rate_drop": 0.6})
    assert out["version"] == 2


def test_publish_without_gate_unchanged():
    agent = agents_mod.create_agent(T, "no-gate-agent")
    agents_mod.save_draft(T, agent["id"], QA_GRAPH)
    out = agents_mod.publish(T, agent["id"], "v1 plain")
    assert out["version"] == 1


def test_gate_config_errors():
    agent_id, ev1, ev2 = _regressed_pair()
    agents_mod.save_draft(T, agent_id, QA_GRAPH_V2_NO_SOURCES)
    with pytest.raises(agents_mod.RegressionGateConfigError):
        agents_mod.publish(T, agent_id, "x",
                           gate={"baseline_eval_id": ev1})
    with pytest.raises(agents_mod.RegressionGateConfigError):
        agents_mod.publish(T, agent_id, "x",
                           gate={"baseline_eval_id": "eval-nope",
                                 "candidate_eval_id": ev2})
    with pytest.raises(agents_mod.RegressionGateConfigError):
        agents_mod.publish(T, agent_id, "x",
                           gate={"baseline_eval_id": ev1,
                                 "candidate_eval_id": ev2,
                                 "max_pass_rate_drop": 1.5})
    # Eval runs belonging to another agent cannot gate this one.
    other = agents_mod.create_agent(T, "other-agent")
    agents_mod.save_draft(T, other["id"], QA_GRAPH)
    ov = agents_mod.publish(T, other["id"], "v1")
    ds = evals.create_dataset(T, "eval-other", [
        {"input": {"question": "How many days to pay an invoice?"},
         "expected": "30 days"}])
    ev_other = evals.run_eval(T, ds["id"], other["id"], ov["version_id"])
    with pytest.raises(agents_mod.RegressionGateConfigError):
        agents_mod.publish(T, agent_id, "x",
                           gate={"baseline_eval_id": ev1,
                                 "candidate_eval_id": ev_other["id"]})


def test_publish_api_gate_returns_422(client, headers_a):
    agent_id, ev1, ev2 = _regressed_pair()
    agents_mod.save_draft(T, agent_id, QA_GRAPH_V2_NO_SOURCES)
    r = client.post(f"/v1/agents/{agent_id}/publish",
                    json={"changelog": "v3 gated",
                          "baseline_eval_id": ev1,
                          "candidate_eval_id": ev2},
                    headers=headers_a)
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "REGRESSION_GATE"
    assert r.json()["detail"]["comparison"]["delta"]["pass_rate"] == -1.0
    # Same endpoint without gate fields publishes as before.
    r = client.post(f"/v1/agents/{agent_id}/publish",
                    json={"changelog": "v3 plain"}, headers=headers_a)
    assert r.status_code == 200
    assert r.json()["version"] == 3
    # Only one gate id -> 400, not a publish.
    r = client.post(f"/v1/agents/{agent_id}/publish",
                    json={"changelog": "v4",
                          "baseline_eval_id": ev1},
                    headers=headers_a)
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "REGRESSION_GATE_INCOMPLETE"
