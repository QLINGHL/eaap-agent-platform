"""Two-stage reranking for knowledge.search (FR-604).

Stage 1 is the existing RRF fusion (vector cosine + BM25). Stage 2 rescores
the best 2*top_k candidates with normalised vector + BM25 + exact-term hit
and truncates to top_k. Reranking is on by default and switchable per call,
per request, per graph node, or globally via EAAP_RERANK_ENABLED.
"""
import pytest

from app import agents as agents_mod
from app import config, engine, knowledge
from conftest import TENANT_A

QUERY = "refund policy window"


def _seed_kb(name: str) -> str:
    """A: repeats one query term; B: all query terms + filler; C: off-topic;
    D: two query terms, short. Stage 1 ties A and B; stage 2 must put B
    ahead of A because B matches every query term verbatim."""
    kb = knowledge.find_kb_by_name(TENANT_A, name)
    if kb is None:
        kb = knowledge.create_kb(TENANT_A, name)
        knowledge.add_document(TENANT_A, kb["id"], "A", "refund " * 4)
        knowledge.add_document(
            TENANT_A, kb["id"], "B",
            "refund policy window "
            + "lorem ipsum dolor sit amet consectetur adipiscing elit " * 2)
        knowledge.add_document(
            TENANT_A, kb["id"], "C", "shipping delivery tracking status update")
        knowledge.add_document(TENANT_A, kb["id"], "D", "refund policy")
    return kb["id"]


def test_exact_hit_ratio():
    assert knowledge.exact_hit_ratio(["refund", "policy", "window"],
                                     ["refund", "refund"]) == pytest.approx(1 / 3)
    assert knowledge.exact_hit_ratio(["refund", "policy"],
                                     ["refund", "policy", "window"]) == 1.0
    assert knowledge.exact_hit_ratio([], ["refund"]) == 0.0
    assert knowledge.exact_hit_ratio(["refund"], []) == 0.0


def test_rerank_scores_weighted_formula():
    scores = knowledge.rerank_scores([
        {"chunk_id": "c1", "vector_score": 1.0, "bm25_score": 2.0,
         "exact_ratio": 0.5},
        {"chunk_id": "c2", "vector_score": 0.5, "bm25_score": 0.0,
         "exact_ratio": 1.0},
    ])
    # c1: 0.5*1.0 + 0.3*1.0 + 0.2*0.5 = 0.9
    assert scores["c1"] == pytest.approx(0.9)
    # c2: 0.5*0.5 + 0.3*0.0 + 0.2*1.0 = 0.45
    assert scores["c2"] == pytest.approx(0.45)
    assert knowledge.rerank_scores([]) == {}


def test_rerank_scores_all_zero_denominators():
    scores = knowledge.rerank_scores([
        {"chunk_id": "c1", "vector_score": 0.0, "bm25_score": 0.0,
         "exact_ratio": 0.5},
    ])
    assert scores["c1"] == pytest.approx(0.1)


def test_rerank_promotes_full_term_match():
    kb_id = _seed_kb("rerank-kb")
    on = knowledge.search(TENANT_A, [kb_id], QUERY, 3, rerank=True)
    assert [r["doc_name"] for r in on] == ["D", "B", "A"]
    assert all("stage1_score" in r for r in on)
    assert all(0.0 <= r["score"] <= 1.0 for r in on)
    # B strictly ahead of A only after reranking.
    assert on[1]["score"] > on[2]["score"]

    off = knowledge.search(TENANT_A, [kb_id], QUERY, 3, rerank=False)
    assert off[0]["doc_name"] == "D"
    assert {r["doc_name"] for r in off} == {"D", "B", "A"}
    assert all("stage1_score" not in r for r in off)
    # Stage 1 ties A and B (RRF rank swap), so B gains nothing there.
    by_name = {r["doc_name"]: r["score"] for r in off}
    assert by_name["B"] == by_name["A"]


def test_rerank_truncates_to_top_k():
    kb_id = _seed_kb("rerank-kb")
    # Pool is 2*top_k = 4, but only top_k survive; B enters the top 2
    # only through reranking.
    top2 = knowledge.search(TENANT_A, [kb_id], QUERY, 2, rerank=True)
    assert [r["doc_name"] for r in top2] == ["D", "B"]


def test_rerank_env_switch(monkeypatch):
    kb_id = _seed_kb("rerank-kb")
    monkeypatch.setenv("EAAP_RERANK_ENABLED", "0")
    assert config.rerank_enabled() is False
    off = knowledge.search(TENANT_A, [kb_id], QUERY, 3)
    assert all("stage1_score" not in r for r in off)
    monkeypatch.setenv("EAAP_RERANK_ENABLED", "1")
    assert config.rerank_enabled() is True
    on = knowledge.search(TENANT_A, [kb_id], QUERY, 3)
    assert [r["doc_name"] for r in on] == ["D", "B", "A"]
    # An explicit per-call flag beats the env switch either way.
    forced = knowledge.search(TENANT_A, [kb_id], QUERY, 3, rerank=True)
    assert [r["doc_name"] for r in forced] == ["D", "B", "A"]


def test_rerank_empty_kb_and_empty_query():
    kb = knowledge.create_kb(TENANT_A, "rerank-empty-kb")
    assert knowledge.search(TENANT_A, [kb["id"]], QUERY, 3) == []
    assert knowledge.search(TENANT_A, [kb["id"]], "   ", 3) == []


def test_search_api_rerank_param(client, headers_a):
    kb_id = _seed_kb("rerank-api-kb")
    r = client.post(f"/v1/knowledge-bases/{kb_id}/search",
                    json={"query": QUERY, "rerank": False}, headers=headers_a)
    assert r.status_code == 200
    assert all("stage1_score" not in hit for hit in r.json()["results"])
    r = client.post(f"/v1/knowledge-bases/{kb_id}/search",
                    json={"query": QUERY, "rerank": True}, headers=headers_a)
    assert r.status_code == 200
    results = r.json()["results"]
    assert [hit["doc_name"] for hit in results] == ["D", "B", "A"]
    assert all("stage1_score" in hit for hit in results)


def _run_kb_graph(rerank_cfg):
    kb_id = _seed_kb("rerank-graph-kb")
    graph = {
        "nodes": [
            {"id": "start", "type": "start"},
            {"id": "kb", "type": "knowledge_retrieval",
             "config": {"kb_ids": [kb_id], "top_k": 3, **rerank_cfg}},
            {"id": "end", "type": "end",
             "config": {"output": "{{nodes.kb.count}}"}},
        ],
        "edges": [{"from": "start", "to": "kb"}, {"from": "kb", "to": "end"}],
    }
    agent = agents_mod.create_agent(TENANT_A, "rerank-graph-agent")
    agents_mod.save_draft(TENANT_A, agent["id"], graph)
    agents_mod.publish(TENANT_A, agent["id"])
    run = engine.execute_run(
        engine.create_run(TENANT_A, agent["id"],
                          {"question": QUERY})["id"])
    trace = engine.get_trace(TENANT_A, run["id"])
    kb_exec = next(e for e in trace["node_executions"]
                   if e["node_id"] == "kb")
    return kb_exec["output"]["chunks"]


def test_engine_knowledge_node_rerank_cfg():
    chunks = _run_kb_graph({})
    assert [c["doc_name"] for c in chunks] == ["D", "B", "A"]
    chunks_off = _run_kb_graph({"rerank": False})
    assert chunks_off[0]["doc_name"] == "D"
    assert all("stage1_score" not in c for c in chunks_off)
