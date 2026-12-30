# EAAP — Enterprise Agent Application Platform (Core Implementation)

A working core implementation of the **EAAP** product specification
(enterprise agent development & runtime platform): agents are defined as
versioned node graphs, executed by a persistent state-machine engine with
per-node checkpoints, human-in-the-loop approvals, a model gateway with
fallback and rate limiting, a validated tool registry, hybrid knowledge
retrieval, and an evaluation center — all behind a multi-tenant REST API.

> **Scope, honestly.** The full PRD describes a 27-week, multi-service
> enterprise build (visual canvas, Firecracker sandbox, MCP fleet, K8s
> operations). This repository implements the **architectural spine** of
> that design as a single runnable FastAPI service, and the
> [FR coverage table](#fr-coverage) below marks every requirement as
> Implemented / Partial / Roadmap. Nothing here is a mockup: the engine,
> persistence, retrieval and evals all run for real, offline, against a
> deterministic mock LLM provider (or a real OpenAI-compatible endpoint
> when configured).

## Quickstart

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.seed          # demo tenant, KB, 2 agents, eval set
.venv/bin/uvicorn app.main:app --port 8077
```

Demo API key: `eaap-demo-key` (tenant is derived from the key — never from
the request body).

```bash
# Run the seeded contract Q&A agent (retrieval-grounded)
curl -X POST localhost:8077/v1/agents/<agent_id>/runs \
  -H "Authorization: Bearer eaap-demo-key" -H 'Content-Type: application/json' \
  -d '{"input": {"question": "How many days do we have to pay an invoice?"}}'

# Ask something the KB cannot answer -> the run pauses for legal review
#   GET  /v1/approvals                       -> pending approval
#   POST /v1/approvals/<id>/decision          {"decision": "approved"}
#   GET  /v1/runs/<run_id>/trace              -> full node/event trace
#   GET  /v1/runs/<run_id>/events             -> SSE stream (Last-Event-ID ok)
```

Tests and live smoke test:

```bash
.venv/bin/python -m pytest tests/ -q   # 155 tests
bash smoke_test.sh                     # real uvicorn + curl, writes smoke_output.txt
```

## Architecture

Control plane vs. runtime plane are separate modules (a control-plane
failure never touches a running execution, per the PRD's design principles):

```
app/
  main.py       REST API (§7.2 core set) + SSE (§7.3) + HTML trace viewer
  agents.py     Agent lifecycle: draft -> validate -> publish (immutable versions)
  graph.py      DSL validation: cycles (controlled loops only), orphans, config
  engine.py     Runtime: persistent state machine, checkpoints, HITL, parallel
  providers.py  Model gateway: provider abstraction, fallback chain, token
                bucket rate limit, token counting + cost estimation
  modeltags.py  Model capability tags (FR-302): registry + env override,
                required_tags checks at publish and gateway routing
  canary.py     Model canary (FR-308): deterministic tenant+run hash split
                to a canary model, percent/registration/tag validation
  tools.py      Tool registry: JSON-Schema arg validation, redacted audit
  knowledge.py  KB ingestion, chunking, hybrid retrieval (vector + BM25, RRF)
  evals.py      Datasets, rule + LLM-judge evaluators, batch re-runs, comparison
  guard.py      Prompt-injection pattern guard (extra, cf. FR-1006)
  db.py         SQLite persistence (PRD §6.3 tables) + hash-chained audit log
  expr.py       Sandboxed expression language + {{template}} rendering
  seed.py       Demo tenant / KB / agents / eval dataset
```

**Graph DSL** — exactly the PRD §7.2 shape. Node types: `start`, `end`,
`llm`, `knowledge_retrieval`, `tool`, `condition`, `code`, `human_review`,
`variable_assign`, `http_request`, `parallel` (fan-out branches), `loop`
(controlled iteration with `max_iterations`). Edges carry `when`
conditions — literal (`"true"`/`"false"`/decision strings) or expressions
over the execution context (`nodes.llm.confidence < 0.6`, `vars.counter`,
`input.question`), evaluated by a whitelisted AST interpreter — no `eval`.

**Crash recovery.** After every node, the engine writes a checkpoint (pc +
full context + loop counters) and a node-execution row with idempotency key
`run_id:node_id:attempt`. Kill the worker mid-run and `POST
/v1/runs/{id}/resume` continues from the last completed node without
re-executing it (covered by a dedicated crash-simulation test).

**HITL.** A `human_review` node creates an approval record and parks the
run in `waiting_approval`. Approve / reject / modify via the approvals API
resumes from the checkpoint and routes the branch by decision. A node
config `timeout_seconds` auto-rejects the approval once it expires
(`POST /v1/approvals/expire` sweep, or lazily on resume); a late human
decision on an expired approval is refused.

**Debug breakpoints (FR-105).** Pass `breakpoints: ["<node_id>", ...]`
when creating a run and it parks in `waiting_approval` *before* the
named node executes (checkpoint saved, `breakpoint.hit` event in the
trace, no approval record created). `POST /v1/runs/{id}/resume`
continues through that node; a loop revisiting it pauses again.
Unknown node ids are rejected at creation (400) instead of silently
never pausing. Single-stepping is still Roadmap.

**Capability tags (FR-302).** Every registered model declares what it can
do (`vision`, `tools`, `json`, `long-context`, `streaming`, `reasoning`,
`audio`; built-in table in `app/modeltags.py`, per-model override via the
`EAAP_MODEL_TAGS` JSON env var, readable at `GET /v1/gateway/models`). An
`llm` node may declare `required_tags: ["vision"]`; publishing is refused
when the node's model lacks a required tag, gateway routing refuses again
at call time (`CAPABILITY_MISSING`, naming the missing tags), and fallback
never silently downgrades to a model without the capability. Nodes that
declare nothing behave exactly as before.

**Model canary (FR-308).** An `llm` node may declare
`canary: {"model": "gpt-4o", "percent": 10}` next to its primary
`model`: that percent of runs are served by the canary model instead,
split by a deterministic hash of tenant + run id (never random, so a
run keeps its route across retries and crash-resume; 0% never routes
to the canary, 100% always does, fractional percents resolve to
0.01%). The canary model must be registered (built-in table or
`EAAP_MODEL_TAGS`) and carry the node's `required_tags`, or publishing
is refused. Each routed execution is marked in the trace: a
`llm.canary_routed` event plus a `canary` block in the node output
(route, selected/primary/canary model, percent, bucket), so canary
and primary runs can be compared before promoting the new model.

**Knowledge.** Documents are chunked with overlap and embedded with a
deterministic hashed bag-of-words embedder (offline; swappable). Retrieval
fuses vector cosine and BM25 rankings with Reciprocal Rank Fusion, returns
citations (`[DocName#chunk]`), supports a relevance floor, and is hard
scoped by tenant.

**Evals.** Datasets of cases with rule evaluators (`contains`,
`not_contains`, `regex`, `json_schema`) or an LLM-as-judge evaluator
(FR-903: `{"type": "llm_judge", "rubric": ..., "reference": ...,
"threshold": 0.7, "model": ...}` — a gateway model scores the answer
0–1 with a reason, at/above threshold passes, the case `expected` is the
reference fallback, and a bad config / judge error / invalid verdict
fails that case with the reason recorded instead of aborting the batch;
the mock provider scores deterministically by keyword coverage so judge
evals run offline) are re-run in batch against any
published agent version; reports include pass rate, average latency and
token cost, and two eval runs can be diffed (metric deltas + per-case pass
flips). Passing both eval run ids to publish turns the diff into a
regression gate (FR-906): a candidate that drops pass rate past the
threshold, or flips any previously passing case to fail, cannot publish.

**Extras (innovation).** A built-in HTML trace viewer (`GET /ui/runs/{id}`)
and a prompt-injection guard that flags suspicious tool arguments / LLM
output in the audit log and on node outputs.

## Demo agents (seeded)

1. **contract-qa** — the PRD §7.2 example: `start → knowledge_retrieval →
   llm → condition(confidence < 0.6) → human_review(legal) → end`, with a
   three-document contracts KB. KB-covered questions answer with citations;
   off-topic questions drop to low confidence and pause for legal review.
2. **report-generator** — `variable_assign → parallel(text_stats +
   current_time) → llm → end`, showing fan-out tool calls and templated,
   structured run output.

## API (core set)

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/agents` | Create agent |
| PUT | `/v1/agents/{id}/draft` | Save draft graph (DSL) |
| POST | `/v1/agents/{id}/validate` | Validate draft graph |
| POST | `/v1/agents/{id}/publish` | Publish immutable version (validates first; optional FR-906 regression gate via `baseline_eval_id` + `candidate_eval_id` + `max_pass_rate_drop`, default 0.05) |
| POST | `/v1/agents/{id}/runs` | Create + start run (optional `breakpoints`: node ids to pause before, FR-105) |
| GET | `/v1/runs/{run_id}` | Run state and result |
| POST | `/v1/runs/{run_id}/cancel` | Cancel a run |
| POST | `/v1/runs/{run_id}/resume` | Resume from last checkpoint |
| GET | `/v1/runs/{run_id}/trace` | Node executions, events, checkpoints |
| GET | `/v1/runs/{run_id}/events` | SSE event stream |
| GET/POST | `/v1/approvals`, `/v1/approvals/{id}/decision`, `/v1/approvals/expire` | HITL queue, decisions, timeout sweep |
| POST | `/v1/knowledge-bases`, `/{id}/documents`, `/{id}/search` | KB management + hybrid search |
| GET/POST | `/v1/tools` | Tool registry / direct tool invocation |
| POST | `/v1/evals/datasets`, `/v1/evals/runs` | Eval datasets and batch runs |
| GET | `/v1/evals/runs/{id}`, `/v1/evals/compare?a=&b=` | Eval report and version diff |
| GET | `/v1/gateway/models` | Model capability-tag registry (FR-302; built-in table + `EAAP_MODEL_TAGS` override) |
| GET | `/v1/usage` | Tenant token/cost usage (includes `budget` status) |
| PUT/GET | `/v1/tenants/me/budget` | Set / read the tenant's monthly LLM spend budget (`budget_usd`, `mode` block/warn) |

## FR coverage

Statuses: **Implemented** = works and is tested · **Partial** = core works,
PRD-grade hardening pending · **Roadmap** = designed, not built here.

| Area | Status | Notes |
|---|---|---|
| FR-101 visual canvas | Roadmap | DSL-first core; the graph JSON is the canvas's data model |
| FR-102 node types | Implemented | 11 of 12 types; sub-graph node is Roadmap (FR-207) |
| FR-103 graph validation | Implemented | Cycle/orphan/config checks; invalid graphs cannot publish |
| FR-104 variables & expressions | Implemented | Sandboxed expression subset, typed templates |
| FR-105 real-time debugging | Partial | Full trace/events/checkpoints + debug breakpoints (`breakpoints` on run creation pauses before the named node in `waiting_approval`, `breakpoint.hit` event, resume continues; unknown node ids rejected); step-into still Roadmap |
| FR-106 versioning | Implemented | Immutable versions; any version runnable by id |
| FR-107 collaboration | Roadmap | |
| FR-108 DSL import/export | Partial | Graph is JSON DSL via API; Git sync Roadmap |
| FR-109 AI graph generation | Roadmap | |
| FR-201 checkpoints & resume | Implemented | Checkpoint after every node; crash-resume tested |
| FR-202 concurrency | Implemented | Parallel branch fan-out with join |
| FR-203 timeout & retry | Partial | Per-node retry with backoff; timeouts on code/http/tool nodes |
| FR-204 idempotency | Implemented | `run:node:attempt` key on every node execution |
| FR-205 streaming | Partial | SSE run/node events with Last-Event-ID replay; token deltas Roadmap |
| FR-206 cancel & pause | Implemented | Cancel flag honored between nodes; HITL pause |
| FR-207 sub-graphs | Roadmap | |
| FR-208 scheduling fairness | Roadmap | |
| FR-209 long runs | Partial | Durable state machine; not soak-tested for 7 days |
| FR-301 providers | Partial | OpenAI-compatible + mock; native Anthropic/domestic protocols Roadmap |
| FR-302 capability tags | Partial | Model registry (`app/modeltags.py`: vision/tools/json/long-context/streaming/reasoning/audio; env `EAAP_MODEL_TAGS` JSON override replaces a model's tag set, malformed config fails loudly); llm nodes declare `required_tags` — publish validation and gateway routing refuse a model missing a required tag, naming it (`CAPABILITY_MISSING`), fallback never downgrades to an incapable model, unknown tag names rejected; registry readable via `GET /v1/gateway/models`; per-tenant tag policy Roadmap |
| FR-303 routing & fallback | Implemented | Primary → fallback chain, tested |
| FR-304 rate limiting | Implemented | Per-tenant token bucket (429-style `RATE_LIMITED`) |
| FR-305 semantic cache | Implemented | In-memory LRU (normalized-prompt key, tenant-scoped, TTL optional) + hit/miss stats via GET /v1/gateway/cache/stats; env EAAP_CACHE_MAX_SIZE / EAAP_CACHE_TTL_SEC |
| FR-306 structured output | Implemented | `Gateway.chat_structured`: schema validation + auto-repair (errors fed back, max 3 repairs); llm nodes take optional `output_schema` / `max_repair_attempts` config |
| FR-307 credential handling | Partial | API keys stored hashed; provider keys via env, never logged |
| FR-308 model canary | Partial | llm nodes declare `canary: {model, percent}` (`app/canary.py`): deterministic tenant+run hash split (0% never, 100% always, 0.01% granularity, stable across retries/resume), percent out of [0, 100] / unknown keys / unregistered canary model rejected at publish, canary must carry the node's `required_tags`; route marked in trace (`llm.canary_routed` event + `canary` block in node output with route/selected model/bucket); per-tenant percent overrides and automatic rollback on error-rate Roadmap |
| FR-401 tool registry | Implemented | Builtins; custom tools register in code |
| FR-402 OpenAPI import | Roadmap | |
| FR-403 MCP client | Roadmap | |
| FR-404 argument validation | Implemented | Schema-checked before execution |
| FR-405 tool auth | Partial | Tenant scoping enforced; per-tool OAuth Roadmap |
| FR-406 tool audit | Implemented | Full calls audited with redacted args |
| FR-407 circuit breaker | Implemented | Per-tool breaker: N consecutive failures pause the tool (CIRCUIT_OPEN), half-open trial after cooldown, reset via POST /v1/tools/{name}/reset; env EAAP_TOOL_BREAKER_THRESHOLD / EAAP_TOOL_BREAKER_COOLDOWN_SEC |
| FR-501–505 code sandbox | Partial | Subprocess with stripped env, timeout, temp cwd — **not** microVM isolation; do not run hostile code |
| FR-601 doc parsing | Partial | Text/Markdown ingestion; PDF/OCR Roadmap |
| FR-602 chunking | Implemented | Paragraph-aware with overlap |
| FR-603 hybrid retrieval | Implemented | Vector + BM25 fused with RRF |
| FR-604 reranking | Implemented | Two-stage: RRF top 2×top_k rescored by normalised vector + BM25 + exact-term hit (0.5/0.3/0.2); on by default, off via `rerank` param or env EAAP_RERANK_ENABLED=0 |
| FR-605 citations | Implemented | `[Doc#chunk]` on every result |
| FR-606 incremental indexing | Roadmap | |
| FR-607 permission filtering | Partial | Hard tenant isolation; document-level ACL Roadmap |
| FR-701–703 multi-agent | Roadmap | |
| FR-704 loop termination | Implemented | `max_iterations` + global step cap |
| FR-801 approvals | Implemented | Approve/reject/modify drives branching |
| FR-802 notifications | Partial | Via API + SSE events; email/IM/webhook Roadmap |
| FR-803 approval timeouts | Implemented | `timeout_seconds` on human_review nodes; expired approvals auto-reject, late decisions refused, parked runs resume down the rejected branch |
| FR-804 feedback → dataset | Roadmap | |
| FR-901 trace | Implemented | run → node → llm/tool, tokens, latency, cost |
| FR-902 datasets | Implemented | Stored, versioned field, JSONL import |
| FR-903 evaluators | Partial | Rule evaluators + LLM-as-judge (`llm_judge`: rubric + optional reference, 0–1 score with reason, threshold default 0.7, mock provider deterministic offline, invalid verdict/judge error fails the case not the batch); human labels Roadmap |
| FR-904 batch re-runs | Implemented | Synchronous batch over any version |
| FR-905 version comparison | Implemented | Metric deltas + per-case flips |
| FR-906 regression gate | Implemented | `POST /v1/agents/{id}/publish` takes optional `baseline_eval_id` + `candidate_eval_id` + `max_pass_rate_drop` (default 0.05): publish is refused (422 `REGRESSION_GATE`, audit `agent.publish_blocked`) when pass rate drops more than the threshold or any previously passing case now fails; without gate fields behaviour is unchanged |
| FR-907 alerting | Roadmap | |
| FR-1001 multi-tenancy | Implemented | tenant_id enforced on every query; isolation tested |
| FR-1002 RBAC | Partial | Approval roles recorded; full permission matrix Roadmap |
| FR-1003 SSO | Roadmap | |
| FR-1004 key management | Partial | Hashing at rest; KMS envelope Roadmap |
| FR-1005 content safety | Partial | Sensitive-value redaction in audit; PII detection Roadmap |
| FR-1006 injection defense | Partial | Pattern guard flags tool args / LLM output (extra) |
| FR-1007 audit log | Implemented | Append-only with SHA-256 hash chain |
| FR-1101 token metering | Implemented | Per run/node/model, aggregated in `/v1/usage` |
| FR-1102 cost attribution | Partial | Tenant → run → node; agent/version rollups Roadmap |
| FR-1103 budgets & quotas | Partial | Rate limiting done; budget stop policies done — monthly USD budget per tenant (`PUT/GET /v1/tenants/me/budget`), `block` refuses new runs over budget (402 `BUDGET_EXCEEDED`, audit `budget.exceeded`), `warn` lets runs through and audits `budget.warning`; hard quotas Roadmap |
| FR-1104 billing export | Roadmap | |
| FR-1201–1205 environments/ops | Roadmap | Single-service deployment; SQLite backup = file copy |
| FR-1301 REST API | Implemented | This service |
| FR-1302 SSE | Implemented | |
| FR-1303 SDKs | Roadmap | |
| FR-1304 webhooks | Roadmap | Events are persisted and streamable; push delivery not built |
| FR-1305 embedding | Roadmap | |
| FR-1401 templates | Partial | Two seeded agents act as starter templates |
| FR-1402/1403 template market | Roadmap | |

## Design decisions

- **Persistent state machine over in-memory DAG walking** — the only way
  HITL pauses and crash recovery compose honestly.
- **SQLite with a single locked connection** — zero-ops for a core build;
  the schema mirrors PRD §6.3 so tables map 1:1 to the production design.
- **Deterministic mock provider** — demos and tests must be reproducible
  offline; its confidence convention (grounded ⇒ 0.92, ungrounded ⇒ 0.30)
  is what drives the demo's confidence gate.
- **Hashed embeddings** — real vector math with zero dependencies; the
  embedder is one function, ready to swap for a model-backed one.
- **Tenant from the API key, always** — request bodies can never name a
  tenant (PRD §7.1), and every query is tenant-scoped.
