"""FR-903 LLM-as-judge evaluator: rubric + optional reference scored
0-1 by a gateway model, pass at/above threshold. The mock provider
scores deterministically (keyword coverage) so these run offline;
invalid judge replies and judge-call errors fail the case with the
reason in the detail instead of aborting the batch.
"""
from app import agents as agents_mod
from app import evals, knowledge

T = "tenant_a"
REFERENCE = "Invoices are due within 30 days, payable by bank transfer."
JUDGE = {"type": "llm_judge",
         "rubric": "Answer states the payment deadline and method",
         "reference": REFERENCE, "model": "mock-1", "threshold": 0.7}


class StubGateway:
    """Gateway stand-in returning a canned judge reply (or raising)."""

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def chat(self, tenant_id, messages, model, temperature=0.2):
        self.calls.append({"tenant_id": tenant_id, "messages": messages,
                           "model": model, "temperature": temperature})
        if self.exc is not None:
            raise self.exc
        return {"text": self.reply, "model": model}


def test_mock_judge_passes_above_threshold():
    ok, detail = evals.evaluate_output(REFERENCE, [JUDGE], tenant_id=T)
    assert ok is True
    assert "llm_judge(score=1.00, threshold=0.70, model=mock-1)=ok" in detail
    assert "covers 8/8 reference terms" in detail


def test_mock_judge_fails_below_threshold_with_reason():
    ok, detail = evals.evaluate_output("We will get back to you soon.",
                                       [JUDGE], tenant_id=T)
    assert ok is False
    assert "score=0.00" in detail and "=FAIL" in detail
    assert "missing:" in detail and "bank" in detail


def test_mock_judge_rubric_only_and_threshold_boundary():
    # No reference: rubric content terms are the target. Candidate covers
    # 3 of {30, days, bank, transfer} = 0.75; score == threshold passes.
    ev = {"type": "llm_judge", "rubric": "Mentions 30 days and bank transfer",
          "model": "mock-1", "threshold": 0.75}
    ok, detail = evals.evaluate_output("Payment is due in 30 days.",
                                       [ev], tenant_id=T)
    assert ok is False  # only 30/days covered -> 0.50
    assert "score=0.50" in detail
    ok, detail = evals.evaluate_output(
        "Payment is due in 30 days by bank.", [ev], tenant_id=T)
    assert ok is True
    assert "score=0.75" in detail and "rubric terms" in detail


def test_judge_default_model_falls_back_to_mock_offline():
    # No model named and no real provider configured: the gateway chain
    # lands on mock-1, so the verdict is still deterministic offline.
    ev = {k: v for k, v in JUDGE.items() if k != "model"}
    ok, detail = evals.evaluate_output(REFERENCE, [ev], tenant_id=T)
    assert ok is True
    assert "model=mock-1" in detail


def test_judge_prompt_carries_rubric_reference_input_candidate():
    stub = StubGateway('{"score": 0.9, "reason": "complete"}')
    ok, detail = evals.evaluate_output(
        "candidate text", [JUDGE], gateway=stub, tenant_id=T,
        case_input={"question": "When is payment due?"})
    assert ok is True
    assert "score=0.90" in detail and "complete" in detail
    call = stub.calls[0]
    assert call["temperature"] == 0
    prompt = call["messages"][0]["content"]
    assert JUDGE["rubric"] in prompt and REFERENCE in prompt
    assert "When is payment due?" in prompt and "candidate text" in prompt


def test_invalid_judge_replies_fail_case_not_batch():
    for reply in ("not json at all",
                  '{"score": 1.5, "reason": "too generous"}',
                  '{"score": -0.2}',
                  '{"score": "high"}',
                  '{"score": true}',
                  '{"reason": "no score here"}',
                  '["score", 0.9]'):
        ok, detail = evals.evaluate_output(
            REFERENCE, [JUDGE], gateway=StubGateway(reply), tenant_id=T)
        assert ok is False, reply
        assert "llm_judge=FAIL: invalid judge" in detail, detail


def test_numeric_string_score_is_accepted():
    stub = StubGateway('{"score": "0.85", "reason": "good"}')
    ok, detail = evals.evaluate_output(REFERENCE, [JUDGE], gateway=stub,
                                       tenant_id=T)
    assert ok is True
    assert "score=0.85" in detail


def test_judge_call_error_fails_case_with_reason():
    stub = StubGateway(exc=RuntimeError("provider unreachable"))
    ok, detail = evals.evaluate_output(REFERENCE, [JUDGE], gateway=stub,
                                       tenant_id=T)
    assert ok is False
    assert "judge call failed: provider unreachable" in detail


def test_bad_judge_config_fails_without_calling_model():
    stub = StubGateway('{"score": 1, "reason": "x"}')
    for ev in ({"type": "llm_judge", "model": "mock-1"},
               {"type": "llm_judge", "rubric": "  ", "model": "mock-1"},
               {"type": "llm_judge", "rubric": "r", "threshold": 1.5},
               {"type": "llm_judge", "rubric": "r", "threshold": "0.7"}):
        ok, detail = evals.evaluate_output(REFERENCE, [ev], gateway=stub,
                                           tenant_id=T)
        assert ok is False, ev
        assert "llm_judge=FAIL:" in detail
    assert stub.calls == []


def test_rule_evaluators_unchanged_and_short_circuit_before_judge():
    ok, detail = evals.evaluate_output(
        "hello world", [{"type": "contains", "value": "hello"},
                        {"type": "regex", "pattern": r"wor.d"}],
        tenant_id=T)
    assert ok is True
    assert detail == "contains('hello')=ok; regex('wor.d')=ok"

    stub = StubGateway('{"score": 1, "reason": "x"}')
    ok, _ = evals.evaluate_output(
        "hello", [{"type": "contains", "value": "absent"}, JUDGE],
        gateway=stub, tenant_id=T)
    assert ok is False
    assert stub.calls == []  # earlier failure never spends a judge call


QA_GRAPH = {
    "nodes": [
        {"id": "start", "type": "start"},
        {"id": "kb", "type": "knowledge_retrieval",
         "config": {"kb_ids": ["judgekb"], "top_k": 3, "min_score": 0.2}},
        {"id": "llm", "type": "llm",
         "config": {"model": "mock-1",
                    "prompt": "SOURCES:\n{{nodes.kb.context}}\n"
                              "QUESTION: {{input.question}}"}},
        {"id": "end", "type": "end", "config": {"output": "{{nodes.llm.text}}"}},
    ],
    "edges": [{"from": "start", "to": "kb"}, {"from": "kb", "to": "llm"},
              {"from": "llm", "to": "end"}],
}


def test_run_eval_with_llm_judge_and_expected_as_reference():
    kb = knowledge.find_kb_by_name(T, "judgekb")
    if kb is None:
        kb = knowledge.create_kb(T, "judgekb")
        knowledge.add_document(
            T, kb["id"], "Payment Terms",
            "Payment terms: invoices are due within 30 days of the "
            "invoice date, payable by bank transfer.")
    agent = agents_mod.create_agent(T, "judge-agent")
    agents_mod.save_draft(T, agent["id"], QA_GRAPH)
    v1 = agents_mod.publish(T, agent["id"], "v1")
    # No explicit reference: the case 'expected' is the reference answer.
    judge = {"type": "llm_judge",
             "rubric": "Answer matches the reference facts",
             "model": "mock-1", "threshold": 0.7}
    ds = evals.create_dataset(T, "judge-baseline", [
        {"input": {"question": "How many days to pay an invoice?"},
         "expected": REFERENCE, "evaluators": [judge]},
        {"input": {"question": "How many days to pay an invoice?"},
         "expected": "Refunds are issued within 14 days to the "
                     "original card.",
         "evaluators": [judge]},
    ])
    ev = evals.run_eval(T, ds["id"], agent["id"], v1["version_id"])
    assert ev["status"] == "completed"
    assert ev["metrics"]["cases"] == 2
    assert ev["metrics"]["pass_rate"] == 0.5
    details = [r["detail"] for r in ev["case_results"]]
    assert all("llm_judge(score=" in d for d in details)
    assert ev["case_results"][0]["passed"] == 1
    assert ev["case_results"][1]["passed"] == 0
