"""Model canary routing (FR-308).

An ``llm`` node may declare a canary model next to its primary model::

    {"model": "gpt-4o-mini", "prompt": "...",
     "canary": {"model": "gpt-4o", "percent": 10}}

``percent`` of runs are served by the canary model instead of the
primary, so a new model can be rolled out gradually and compared in
traces before it becomes the default. The split is a deterministic
hash of ``tenant_id + run_id`` — never random — so the same run always
takes the same route (retries, crash-resume and parallel branches
cannot flip a run between models mid-flight), while different runs of
the same tenant spread across the percent range. The bucket is
computed at 0.01% granularity (10,000 buckets), so fractional percents
like ``2.5`` work; ``0`` never routes to the canary and ``100`` always
does.

The canary model must be registered (built-in table or the
``EAAP_MODEL_TAGS`` override in :mod:`app.modeltags`): an unknown
model name is a configuration error rejected at publish time, not a
surprise at call time. A canary model must also carry every tag in the
node's ``required_tags`` (FR-302) — routing a vision node to a
text-only canary for 10% of runs would be a silent capability
downgrade. Nodes that declare no ``canary`` behave exactly as before.
"""
import hashlib
import math

from . import modeltags

# 10,000 buckets => percent resolution of 0.01.
_BUCKETS = 10_000


def validate_canary(value, where: str = "canary") -> list[str]:
    """Shape/range/registration errors for a canary config; [] when usable.

    ``None`` is accepted (no canary declared). Anything else must be an
    object with exactly ``model`` (a registered model name) and
    ``percent`` (a number in [0, 100]; booleans and NaN/inf rejected).
    Unknown keys are rejected so a typo like ``percnet`` cannot quietly
    disable the split.
    """
    if value is None:
        return []
    if not isinstance(value, dict):
        return [f"{where} must be an object with 'model' and 'percent'"]
    errors = []
    unknown_keys = sorted(set(value) - {"model", "percent"})
    if unknown_keys:
        errors.append(
            f"{where}: unknown key(s) {', '.join(unknown_keys)}"
            " (allowed: model, percent)")
    model = value.get("model")
    if not isinstance(model, str) or not model.strip():
        errors.append(f"{where}.model must be a non-empty model name string")
    elif model not in modeltags.registry():
        errors.append(
            f"{where}.model '{model}' is not a registered model"
            " (register it via EAAP_MODEL_TAGS or use a built-in model;"
            f" registered: {', '.join(sorted(modeltags.registry()))})")
    percent = value.get("percent")
    if isinstance(percent, bool) \
            or not isinstance(percent, (int, float)) \
            or not math.isfinite(percent) \
            or not 0 <= percent <= 100:
        errors.append(
            f"{where}.percent must be a number between 0 and 100,"
            f" got {percent!r}")
    return errors


def bucket_for(tenant_id: str, run_id: str) -> int:
    """Deterministic bucket in [0, 10000) for a tenant's run.

    SHA-256 of ``tenant_id:run_id`` (first 8 bytes), so the assignment
    is stable across processes and restarts and spreads uniformly
    over run ids. Tenant is part of the key so two tenants' runs with
    the same id shape do not correlate.
    """
    digest = hashlib.sha256(f"{tenant_id}:{run_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % _BUCKETS


def route(tenant_id: str, run_id: str, primary_model: str,
          canary) -> dict:
    """Pick the model for one llm-node execution.

    Returns a trace-ready dict: ``route`` is ``"canary"`` or
    ``"primary"``, ``selected_model`` the model to call, plus the
    ``bucket`` (0–9999, i.e. bucket/100 is the run's percent position)
    and the declared ``percent``. With no canary declared the primary
    always wins and ``percent`` is None. Raises ValueError on a
    malformed canary config — publish validation should have caught
    it, but a hand-edited stored graph must fail loudly, not silently
    serve the primary.
    """
    errors = validate_canary(canary)
    if errors:
        raise ValueError("; ".join(errors))
    bucket = bucket_for(tenant_id, run_id)
    if canary is None:
        return {"route": "primary", "selected_model": primary_model,
                "primary_model": primary_model, "canary_model": None,
                "percent": None, "bucket": bucket}
    percent = canary["percent"]
    # bucket/100 < percent  <=>  bucket < percent*100. At percent=0 no
    # bucket qualifies; at 100 every bucket (max 9999) does.
    to_canary = bucket < percent * 100
    return {
        "route": "canary" if to_canary else "primary",
        "selected_model": canary["model"] if to_canary else primary_model,
        "primary_model": primary_model,
        "canary_model": canary["model"],
        "percent": percent,
        "bucket": bucket,
    }
