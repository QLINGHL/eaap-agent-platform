"""Tenant spend budgets (FR-1103).

A tenant may set a monthly USD budget for LLM spend. Spend is the
month-to-date `cost_usd` total already tracked in `quota_usage`
(`db.add_usage` records it per LLM node, see engine._node_llm).

Modes:
- "block": creating a new run while over budget is refused (402
  BUDGET_EXCEEDED) and a `budget.exceeded` audit event is written.
- "warn": the run is still created, but a `budget.warning` audit event
  is written so the overage is visible.

No budget set means no enforcement. The window is the current UTC
calendar month, matching the daily period key `quota_usage` uses.
"""
import time

from . import db

MODES = ("block", "warn")


class BudgetError(ValueError):
    """Bad budget configuration (rejected with 400)."""


class BudgetExceededError(ValueError):
    """Tenant is over budget and the budget mode is "block"."""

    def __init__(self, status: dict):
        self.status = status
        super().__init__(
            f"tenant budget exceeded: spent ${status['spent']:.4f} of "
            f"${status['budget_usd']:.4f} monthly budget")


def _month_prefix() -> str:
    return time.strftime("%Y-%m", time.gmtime())


def current_spend(tenant_id: str) -> float:
    """Month-to-date LLM spend (USD) for the tenant."""
    row = db.q1(
        "SELECT COALESCE(SUM(used), 0) AS total FROM quota_usage"
        " WHERE tenant_id=? AND metric='cost_usd' AND period LIKE ?",
        (tenant_id, _month_prefix() + "%"))
    return float(row["total"]) if row else 0.0


def get_budget(tenant_id: str) -> dict | None:
    row = db.q1("SELECT * FROM tenant_budgets WHERE tenant_id=?", (tenant_id,))
    return dict(row) if row else None


def budget_status(tenant_id: str) -> dict | None:
    """Budget + spend snapshot, or None when the tenant set no budget."""
    budget = get_budget(tenant_id)
    if budget is None:
        return None
    spent = current_spend(tenant_id)
    return {
        "budget_usd": budget["budget_usd"],
        "mode": budget["mode"],
        "spent": spent,
        "remaining": budget["budget_usd"] - spent,
        "over": spent > budget["budget_usd"],
    }


def set_budget(tenant_id: str, budget_usd: float, mode: str = "block") -> dict:
    if mode not in MODES:
        raise BudgetError(f"mode must be one of {', '.join(MODES)}")
    try:
        budget_usd = float(budget_usd)
    except (TypeError, ValueError):
        raise BudgetError("budget_usd must be a number")
    if budget_usd != budget_usd or budget_usd in (float("inf"), float("-inf")) \
            or budget_usd <= 0:
        raise BudgetError("budget_usd must be a positive number")
    db.x("INSERT INTO tenant_budgets (tenant_id, budget_usd, mode, updated_at)"
         " VALUES (?,?,?,?)"
         " ON CONFLICT(tenant_id) DO UPDATE SET"
         " budget_usd=excluded.budget_usd, mode=excluded.mode,"
         " updated_at=excluded.updated_at",
         (tenant_id, budget_usd, mode, db.now_ts()))
    db.audit(tenant_id, "api", "budget.set", f"tenant:{tenant_id}",
             {"budget_usd": budget_usd, "mode": mode})
    return budget_status(tenant_id)


def enforce_budget(tenant_id: str) -> dict | None:
    """Check the tenant's budget before a new run is created.

    Returns the budget status (or None when no budget is set). Raises
    BudgetExceededError in "block" mode when the tenant is over budget;
    in "warn" mode the run may proceed and the overage is audited."""
    status = budget_status(tenant_id)
    if status is None or not status["over"]:
        return status
    detail = {"budget_usd": status["budget_usd"], "mode": status["mode"],
              "spent": status["spent"]}
    if status["mode"] == "warn":
        db.audit(tenant_id, "engine", "budget.warning",
                 f"tenant:{tenant_id}", detail)
        return status
    db.audit(tenant_id, "engine", "budget.exceeded",
             f"tenant:{tenant_id}", detail)
    raise BudgetExceededError(status)
