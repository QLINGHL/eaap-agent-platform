"""FR-302 model capability tags: registry + env override, llm nodes declare
required_tags, publish validation and gateway routing refuse a model that
lacks a required tag (naming it), unknown tag names are rejected, and
declaring nothing keeps the old behaviour exactly.
"""
import pytest

from app import agents as agents_mod
from app import db, modeltags
from app.graph import GraphValidationError, validate_graph
from app.providers import Gateway, ProviderError

T = "tenant_a"
MSG = [{"role": "user", "content": "hello"}]


def _graph(model="mock-1", required_tags="ABSENT"):
    cfg = {"model": model, "prompt": "Say hi"}
    if required_tags != "ABSENT":
        cfg["required_tags"] = required_tags
    return {
        "nodes": [
            {"id": "start", "type": "start", "config": {}},
            {"id": "llm", "type": "llm", "config": cfg},
            {"id": "end", "type": "end", "config": {}},
        ],
        "edges": [{"from": "start", "to": "llm"},
                  {"from": "llm", "to": "end"}],
    }


# -- registry ---------------------------------------------------------------

def test_builtin_registry_and_unregistered_model():
    assert modeltags.model_tags("mock-1") == {"tools", "json"}
    assert "vision" in modeltags.model_tags("gpt-4o")
    assert modeltags.model_tags("no-such-model") == frozenset()
    assert modeltags.missing_tags("mock-1", ["json", "vision"]) == ["vision"]
    assert modeltags.missing_tags("mock-1", None) == []
    reg = modeltags.registry()
    assert reg["gpt-4o-mini"] == sorted(reg["gpt-4o-mini"])


def test_env_override_registers_and_replaces(monkeypatch):
    monkeypatch.setenv(
        "EAAP_MODEL_TAGS",
        '{"my-vision": ["vision", "json"], "mock-1": ["json"]}')
    assert modeltags.model_tags("my-vision") == {"vision", "json"}
    # Override replaces, not merges: tools is stripped from mock-1.
    assert modeltags.model_tags("mock-1") == {"json"}
    assert modeltags.registry()["my-vision"] == ["json", "vision"]


def test_env_override_malformed_fails_loudly(monkeypatch):
    monkeypatch.setenv("EAAP_MODEL_TAGS", "not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        modeltags.model_tags("mock-1")
    monkeypatch.setenv("EAAP_MODEL_TAGS", '{"m": ["vison"]}')
    with pytest.raises(ValueError, match="unknown capability tag 'vison'"):
        modeltags.model_tags("m")
    monkeypatch.setenv("EAAP_MODEL_TAGS", '["vision"]')
    with pytest.raises(ValueError, match="must be a JSON object"):
        modeltags.registry()


def test_validate_tags_shapes():
    assert modeltags.validate_tags(None) == []
    assert modeltags.validate_tags([]) == []
    assert modeltags.validate_tags(["vision", "vision"]) == []
    assert "must be a list" in modeltags.validate_tags("vision")[0]
    assert "must be strings" in modeltags.validate_tags([3])[0]
    assert "unknown capability tag 'telepathy'" in \
        modeltags.validate_tags(["telepathy"])[0]
    assert modeltags.normalize_tags(["json", "vision", "json"]) == \
        ["json", "vision"]


# -- graph validation / publish ----------------------------------------------

def test_satisfied_required_tags_validate_and_publish():
    spec = _graph("gpt-4o", ["vision", "json"])
    assert validate_graph(spec) == []
    agent = agents_mod.create_agent(T, "tags-ok")
    agents_mod.save_draft(T, agent["id"], spec)
    published = agents_mod.publish(T, agent["id"], "v1")
    assert published["version"] == 1


def test_missing_tag_blocks_publish_naming_the_tag():
    spec = _graph("mock-1", ["vision", "audio"])
    errors = validate_graph(spec)
    assert len(errors) == 1
    assert "model 'mock-1' is missing required capability tag(s):" in errors[0]
    assert "vision" in errors[0] and "audio" in errors[0]
    agent = agents_mod.create_agent(T, "tags-missing")
    agents_mod.save_draft(T, agent["id"], spec)
    with pytest.raises(GraphValidationError, match="vision"):
        agents_mod.publish(T, agent["id"], "v1")
    row = db.q1("SELECT COUNT(*) AS n FROM agent_versions WHERE agent_id=?",
                (agent["id"],))
    assert row["n"] == 0  # blocked publish creates no version


def test_no_required_tags_behaviour_unchanged():
    # Unregistered model, no requirement: still validates and publishes.
    assert validate_graph(_graph("totally-unknown-model")) == []
    assert validate_graph(_graph("mock-1", [])) == []
    # But the same unknown model fails closed once a tag is required.
    errors = validate_graph(_graph("totally-unknown-model", ["json"]))
    assert any("missing required capability" in e for e in errors)


def test_unknown_or_malformed_required_tags_rejected():
    errors = validate_graph(_graph("gpt-4o", ["vison"]))
    assert any("unknown capability tag 'vison'" in e for e in errors)
    errors = validate_graph(_graph("gpt-4o", "vision"))
    assert any("required_tags must be a list" in e for e in errors)
    errors = validate_graph(_graph("gpt-4o", [42]))
    assert any("entries must be strings" in e for e in errors)


def test_env_override_lets_custom_model_publish(monkeypatch):
    monkeypatch.setenv("EAAP_MODEL_TAGS", '{"house-model": ["vision"]}')
    assert validate_graph(_graph("house-model", ["vision"])) == []


# -- gateway routing ----------------------------------------------------------

def test_gateway_refuses_missing_tag_before_calling_provider():
    gw = Gateway()
    with pytest.raises(ProviderError) as exc:
        gw.chat(T, MSG, "mock-1", required_tags=["vision"])
    assert exc.value.code == "CAPABILITY_MISSING"
    assert exc.value.retryable is False
    assert "vision" in str(exc.value)


def test_gateway_satisfied_and_undeclared_tags_pass():
    gw = Gateway()
    res = gw.chat(T, MSG, "mock-1", required_tags=["json", "tools"])
    assert res["model"] == "mock-1" and res["text"]
    # No requirement: unregistered model still routes to the mock fallback.
    res = gw.chat(T, MSG, "totally-unknown-model")
    assert res["model"] == "mock-1"


def test_gateway_unknown_tag_is_config_error():
    gw = Gateway()
    with pytest.raises(ValueError, match="unknown capability tag"):
        gw.chat(T, MSG, "mock-1", required_tags=["telepathy"])


def test_gateway_never_falls_back_to_incapable_model():
    # gpt-4o carries vision in the registry, but with no real provider
    # configured the chain would serve the text-only mock — refuse instead
    # of silently downgrading. json is fine: the mock carries it.
    gw = Gateway()
    assert gw.real is None  # test env has no LLM endpoint configured
    with pytest.raises(ProviderError) as exc:
        gw.chat(T, MSG, "gpt-4o", required_tags=["vision"])
    assert exc.value.code == "CAPABILITY_MISSING"
    res = gw.chat(T, MSG, "gpt-4o", required_tags=["json"])
    assert res["model"] == "mock-1"  # mock carries json, chain survives


def test_gateway_fallback_keeps_capable_attempts():
    # mock-fail always raises; the mock-1 fallback carries json, so the
    # required-tag filter must keep it and the call still succeeds.
    gw = Gateway()
    res = gw.chat(T, MSG, "mock-fail", required_tags=["json"])
    assert res["model"] == "mock-1" and res["fallback_used"] is True


def test_chat_structured_enforces_required_tags():
    gw = Gateway()
    schema = {"type": "object", "properties": {"a": {"type": "string"}},
              "required": ["a"]}
    with pytest.raises(ProviderError) as exc:
        gw.chat_structured(T, MSG, "mock-1", schema,
                           required_tags=["vision"])
    assert exc.value.code == "CAPABILITY_MISSING"


def test_models_endpoint(client, headers_a):
    resp = client.get("/v1/gateway/models", headers=headers_a)
    assert resp.status_code == 200
    body = resp.json()
    assert "vision" in body["known_tags"]
    assert body["models"]["mock-1"] == ["json", "tools"]
    assert "vision" in body["models"]["gpt-4o"]
