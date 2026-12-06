"""Agent lifecycle: create, draft, validate, publish (immutable versions,
FR-106). Publishing re-validates the graph — invalid graphs cannot publish.
FR-906: publishing can take an optional regression gate — two eval runs are
compared first, and a regressed candidate cannot publish.
"""
from . import db, evals
from .graph import assert_valid, validate_graph


class RegressionGateError(Exception):
    """Raised when the FR-906 regression gate blocks a publish."""

    def __init__(self, message: str, comparison: dict):
        super().__init__(message)
        self.comparison = comparison


class RegressionGateConfigError(ValueError):
    """Raised when the gate parameters themselves are unusable
    (missing eval id, eval belongs to another agent, bad threshold)."""


def check_regression_gate(tenant_id: str, baseline_eval_id: str,
                          candidate_eval_id: str,
                          max_pass_rate_drop: float = 0.05
                          ) -> tuple[list[str], dict]:
    """Compare baseline vs candidate eval runs.

    Returns (reasons, comparison): reasons is empty when the candidate may
    publish. A publish is blocked when the pass rate drops more than the
    threshold, or when any case that passed in the baseline now fails —
    even if the drop itself is within the threshold.
    """
    comparison = evals.compare_evals(tenant_id, baseline_eval_id,
                                     candidate_eval_id)
    baseline_rate = comparison["a"]["metrics"].get("pass_rate") or 0
    candidate_rate = comparison["b"]["metrics"].get("pass_rate") or 0
    drop = round(baseline_rate - candidate_rate, 4)
    regressions = [f for f in comparison["case_flips"]
                   if f["a_passed"] and not f["b_passed"]]
    reasons = []
    if drop > max_pass_rate_drop:
        reasons.append(
            f"pass_rate dropped {drop:.4f} (baseline {baseline_rate}, "
            f"candidate {candidate_rate}) > max {max_pass_rate_drop}")
    if regressions:
        reasons.append(
            f"{len(regressions)} previously passing case(s) now fail: "
            f"{[f['case_idx'] for f in regressions]}")
    return reasons, comparison


def create_agent(tenant_id: str, name: str, description: str = "") -> dict:
    agent_id = db.new_id("agt")
    now = db.now_ts()
    db.x("INSERT INTO agents (id, tenant_id, name, description, status,"
         " created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
         (agent_id, tenant_id, name, description, "draft", now, now))
    db.audit(tenant_id, "api", "agent.created", f"agent:{agent_id}",
             {"name": name})
    return get_agent(tenant_id, agent_id)


def get_agent(tenant_id: str, agent_id: str) -> dict | None:
    row = db.q1("SELECT * FROM agents WHERE id=? AND tenant_id=?",
                (agent_id, tenant_id))
    if row is None:
        return None
    agent = dict(row)
    agent["draft_spec"] = db.jload(agent["draft_spec"])
    versions = db.q("SELECT id, version, changelog, created_at FROM"
                    " agent_versions WHERE agent_id=? ORDER BY version",
                    (agent_id,))
    agent["versions"] = [dict(v) for v in versions]
    return agent


def list_agents(tenant_id: str) -> list[dict]:
    rows = db.q("SELECT id FROM agents WHERE tenant_id=? ORDER BY created_at",
                (tenant_id,))
    return [get_agent(tenant_id, r["id"]) for r in rows]


def save_draft(tenant_id: str, agent_id: str, spec: dict) -> dict:
    agent = get_agent(tenant_id, agent_id)
    if agent is None:
        raise ValueError("agent not found")
    db.x("UPDATE agents SET draft_spec=?, updated_at=? WHERE id=?",
         (db.jdump(spec), db.now_ts(), agent_id))
    return get_agent(tenant_id, agent_id)


def validate_draft(tenant_id: str, agent_id: str) -> list[str]:
    agent = get_agent(tenant_id, agent_id)
    if agent is None:
        raise ValueError("agent not found")
    if agent["draft_spec"] is None:
        return ["agent has no draft graph"]
    return validate_graph(agent["draft_spec"])


def publish(tenant_id: str, agent_id: str, changelog: str = "",
            gate: dict | None = None) -> dict:
    """Publish the draft as a new immutable version.

    gate (optional, FR-906): {"baseline_eval_id", "candidate_eval_id",
    "max_pass_rate_drop" (default 0.05)}. When given, the two eval runs are
    compared first; a regressed candidate is refused with
    RegressionGateError and no version is created. Without a gate the
    behaviour is unchanged.
    """
    agent = get_agent(tenant_id, agent_id)
    if agent is None:
        raise ValueError("agent not found")
    if agent["draft_spec"] is None:
        raise ValueError("agent has no draft graph to publish")
    assert_valid(agent["draft_spec"])  # raises GraphValidationError
    if gate is not None:
        baseline_id = gate.get("baseline_eval_id")
        candidate_id = gate.get("candidate_eval_id")
        if not baseline_id or not candidate_id:
            raise RegressionGateConfigError(
                "regression gate needs baseline_eval_id and"
                " candidate_eval_id")
        max_drop = gate.get("max_pass_rate_drop", 0.05)
        if not isinstance(max_drop, (int, float)) or not 0 <= max_drop <= 1:
            raise RegressionGateConfigError(
                "max_pass_rate_drop must be between 0 and 1")
        for eval_id in (baseline_id, candidate_id):
            ev = evals.get_eval(tenant_id, eval_id)
            if ev is None:
                raise RegressionGateConfigError(
                    f"eval run not found: {eval_id}")
            if ev.get("agent_id") != agent_id:
                raise RegressionGateConfigError(
                    "regression gate eval runs must belong to this agent")
        reasons, comparison = check_regression_gate(
            tenant_id, baseline_id, candidate_id, max_drop)
        if reasons:
            db.audit(tenant_id, "api", "agent.publish_blocked",
                     f"agent:{agent_id}",
                     {"reasons": reasons, "comparison": comparison,
                      "baseline_eval_id": baseline_id,
                      "candidate_eval_id": candidate_id})
            raise RegressionGateError("; ".join(reasons), comparison)
    last = db.q1("SELECT COALESCE(MAX(version),0) AS v FROM agent_versions"
                 " WHERE agent_id=?", (agent_id,))
    version_no = (last["v"] if last else 0) + 1
    version_id = db.new_id("ver")
    db.x("INSERT INTO agent_versions (id, agent_id, tenant_id, version,"
         " graph_spec, changelog, created_by, created_at)"
         " VALUES (?,?,?,?,?,?,?,?)",
         (version_id, agent_id, tenant_id, version_no,
          db.jdump(agent["draft_spec"]), changelog, "api", db.now_ts()))
    db.x("UPDATE agents SET current_version_id=?, status='published',"
         " updated_at=? WHERE id=?", (version_id, db.now_ts(), agent_id))
    db.audit(tenant_id, "api", "agent.published", f"agent:{agent_id}",
             {"version": version_no, "version_id": version_id})
    return {"agent_id": agent_id, "version_id": version_id,
            "version": version_no}
