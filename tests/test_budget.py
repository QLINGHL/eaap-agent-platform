"""FR-1103 budget stop policies: block/warn modes on run creation."""
import hashlib

import pytest

from app import db

TENANT = "tenant_budget"
KEY = "test-key-budget"

GRAPH = {
    "nodes": [
        {"id": "start", "type": "start"},
        {"id": "end", "type": "end", "config": {"output": "done"}},
    ],
    "edges": [{"from": "start", "to": "end"}],
}


@pytest.fixture(scope="module", autouse=True)
def _tenant():
    if db.q1("SELECT id FROM tenants WHERE id=?", (TENANT,)) is None:
        db.x("INSERT INTO tenants (id, name, plan, status, created_at)"
             " VALUES (?,?,?,?,?)", (TENANT, TENANT, "pro", "active",
                                     db.now_ts()))
        db.x("INSERT INTO api_keys (id, tenant_id, key_hash, scopes, created_at)"
             " VALUES (?,?,?,?,?)",
             (db.new_id("key"), TENANT,
              hashlib.sha256(KEY.encode()).hexdigest(), '["*"]', db.now_ts()))
    return True


@pytest.fixture(scope="module")
def headers():
    return {"Authorization": f"Bearer {KEY}"}


def _published_agent(client, headers):
    r = client.post("/v1/agents", json={"name": "budget-agent"},
                    headers=headers)
    assert r.status_code == 200
    agent_id = r.json()["id"]
    r = client.put(f"/v1/agents/{agent_id}/draft", json={"graph": GRAPH},
                   headers=headers)
    assert r.status_code == 200
    r = client.post(f"/v1/agents/{agent_id}/publish",
                    json={"changelog": "v1"}, headers=headers)
    assert r.status_code == 200
    return agent_id


def _runs_count():
    row = db.q1("SELECT COUNT(*) AS n FROM runs WHERE tenant_id=?", (TENANT,))
    return row["n"]


def _audit_actions(action):
    return db.q("SELECT * FROM audit_logs WHERE tenant_id=? AND action=?",
                (TENANT, action))


def test_no_budget_run_allowed(client, headers):
    agent_id = _published_agent(client, headers)
    r = client.post(f"/v1/agents/{agent_id}/runs", json={"input": {}},
                    headers=headers)
    assert r.status_code == 200
    assert r.json()["status"] in ("queued", "running", "completed")


def test_set_and_get_budget(client, headers):
    r = client.put("/v1/tenants/me/budget",
                   json={"budget_usd": 10, "mode": "block"}, headers=headers)
    assert r.status_code == 200
    assert r.json()["budget_usd"] == 10
    assert r.json()["mode"] == "block"
    assert r.json()["over"] is False
    r = client.get("/v1/tenants/me/budget", headers=headers)
    assert r.json()["budget_usd"] == 10
    assert r.json()["spent"] >= 0.0


def test_invalid_budget_rejected(client, headers):
    for body in ({"budget_usd": 0}, {"budget_usd": -5},
                 {"budget_usd": 10, "mode": "panic"}):
        r = client.put("/v1/tenants/me/budget", json=body, headers=headers)
        assert r.status_code == 400
        assert r.json()["detail"]["code"] == "BUDGET_INVALID"


def test_block_mode_refuses_run_over_budget(client, headers):
    agent_id = _published_agent(client, headers)
    client.put("/v1/tenants/me/budget",
               json={"budget_usd": 0.01, "mode": "block"}, headers=headers)
    db.add_usage(TENANT, "cost_usd", 1.0)
    before = _runs_count()
    r = client.post(f"/v1/agents/{agent_id}/runs", json={"input": {}},
                    headers=headers)
    assert r.status_code == 402
    assert r.json()["detail"]["code"] == "BUDGET_EXCEEDED"
    assert r.json()["detail"]["budget"]["spent"] > 0.01
    assert _runs_count() == before  # no run row was created
    assert len(_audit_actions("budget.exceeded")) >= 1


def test_warn_mode_allows_run_but_audits(client, headers):
    agent_id = _published_agent(client, headers)
    client.put("/v1/tenants/me/budget",
               json={"budget_usd": 0.01, "mode": "warn"}, headers=headers)
    r = client.post(f"/v1/agents/{agent_id}/runs", json={"input": {}},
                    headers=headers)
    assert r.status_code == 200
    assert len(_audit_actions("budget.warning")) >= 1


def test_under_budget_run_allowed(client, headers):
    agent_id = _published_agent(client, headers)
    client.put("/v1/tenants/me/budget",
               json={"budget_usd": 100, "mode": "block"}, headers=headers)
    r = client.post(f"/v1/agents/{agent_id}/runs", json={"input": {}},
                    headers=headers)
    assert r.status_code == 200


def test_budget_visible_in_usage(client, headers):
    usage = client.get("/v1/usage", headers=headers).json()
    assert usage["budget"]["budget_usd"] == 100
    assert usage["budget"]["over"] is False
    assert usage["budget"]["spent"] >= 1.0
