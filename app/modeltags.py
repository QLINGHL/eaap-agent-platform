"""Model capability tags (FR-302).

Each registered model declares what it can do — ``vision``, ``tools``,
``json`` (structured output), ``long-context``, ``streaming``,
``reasoning``, ``audio``. An ``llm`` node may declare ``required_tags``;
graph validation (so publishing) and gateway routing both refuse a model
that is missing any required tag, naming the missing ones, instead of
letting the run fail obscurely at call time.

The registry is a built-in table, overridable per model with the
``EAAP_MODEL_TAGS`` environment variable — a JSON object mapping model
name to a list of tags, e.g.::

    EAAP_MODEL_TAGS='{"my-vision-model": ["vision", "json"],
                      "mock-1": ["json"]}'

An override *replaces* that model's tag set (it does not merge), so an
operator can also strip a tag the built-in table claims. Models absent
from both the table and the override have no tags: they still work for
nodes that declare no ``required_tags`` (behaviour unchanged), but any
requirement on them fails closed. Unknown tag names — in a graph or in
the environment override — are rejected rather than silently ignored,
so a typo like ``vison`` cannot quietly disable the check.
"""
import json

from . import config

KNOWN_TAGS = frozenset({
    "vision", "tools", "json", "long-context", "streaming",
    "reasoning", "audio",
})

# Built-in registry. Conservative: only capabilities the model family is
# documented to have. The offline mock can follow JSON instructions well
# enough for structured-output demos and stands in for tool-calling
# models, but it has no vision/audio and a small effective context.
DEFAULT_MODEL_TAGS: dict[str, frozenset[str]] = {
    "mock-1": frozenset({"tools", "json"}),
    "mock-fail": frozenset({"tools", "json"}),
    "gpt-4o": frozenset({"vision", "tools", "json", "long-context",
                         "streaming", "audio"}),
    "gpt-4o-mini": frozenset({"vision", "tools", "json", "long-context",
                              "streaming"}),
}


class CapabilityError(ValueError):
    """A model is missing capability tags a caller requires (FR-302)."""

    def __init__(self, model: str, missing: list[str]):
        self.model = model
        self.missing = list(missing)
        super().__init__(
            f"model '{model}' is missing required capability tag(s): "
            + ", ".join(self.missing))


def _overrides() -> dict[str, frozenset[str]]:
    """Parse EAAP_MODEL_TAGS; malformed config fails loudly, never open."""
    raw = config.model_tags_env().strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"EAAP_MODEL_TAGS is not valid JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(
            "EAAP_MODEL_TAGS must be a JSON object mapping model name to"
            " a list of capability tags")
    out: dict[str, frozenset[str]] = {}
    for model, tags in parsed.items():
        errors = validate_tags(tags, where=f"EAAP_MODEL_TAGS['{model}']")
        if errors:
            raise ValueError("; ".join(errors))
        out[str(model)] = frozenset(tags)
    return out


def validate_tags(value, where: str = "required_tags") -> list[str]:
    """Shape/known-tag errors for a tag list; [] when usable.

    ``None`` is accepted (no requirement declared). An empty list is also
    accepted and means the same. Duplicates are tolerated (deduplicated
    by callers). Anything else — non-list, non-string entries, unknown
    tag names — is an error naming the offending value.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        return [f"{where} must be a list of capability tag strings"]
    errors = []
    for tag in value:
        if not isinstance(tag, str):
            errors.append(f"{where} entries must be strings, got {tag!r}")
        elif tag not in KNOWN_TAGS:
            errors.append(
                f"{where}: unknown capability tag '{tag}'"
                f" (known: {', '.join(sorted(KNOWN_TAGS))})")
    return errors


def normalize_tags(value) -> list[str]:
    """Deduplicated tag list in declaration order; [] for None/empty.

    Assumes :func:`validate_tags` already passed.
    """
    if not value:
        return []
    seen: list[str] = []
    for tag in value:
        if tag not in seen:
            seen.append(tag)
    return seen


def registry() -> dict[str, list[str]]:
    """Effective registry (built-in table + env overrides), sorted tags."""
    merged = dict(DEFAULT_MODEL_TAGS)
    merged.update(_overrides())
    return {model: sorted(tags) for model, tags in sorted(merged.items())}


def model_tags(model: str) -> frozenset[str]:
    """Tags registered for ``model``; empty for unregistered models."""
    overrides = _overrides()
    if model in overrides:
        return overrides[model]
    return DEFAULT_MODEL_TAGS.get(model, frozenset())


def missing_tags(model: str, required) -> list[str]:
    """Required tags ``model`` lacks, in declaration order."""
    have = model_tags(model)
    return [t for t in normalize_tags(required) if t not in have]


def check_model(model: str, required) -> None:
    """Raise CapabilityError naming every required tag ``model`` lacks.

    No requirement (None/empty) always passes, so existing graphs and
    gateway calls are unaffected. Unknown required tag names raise
    ValueError — they are a configuration error, not a missing tag.
    """
    errors = validate_tags(required)
    if errors:
        raise ValueError("; ".join(errors))
    missing = missing_tags(model, required)
    if missing:
        raise CapabilityError(model, missing)
