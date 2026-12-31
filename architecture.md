# Architecture

How the NL Analytics Agent is designed, and why. The original brief is
[`Project-Design-Document.txt`](Project-Design-Document.txt); usage and results are in the
[README](README.md); the dataset's answer key is [`data/DATA_CARD.md`](data/DATA_CARD.md).

**Contents:** [1 Goals](#1-goals-and-constraints) ·
[2 System design](#2-ai-system-design) ·
[3 Backend](#3-backend) ·
[4 Agent](#4-ai-agent) ·
[5 LLM layer](#5-llm-layer) ·
[6 RAG](#6-rag) ·
[7 Evals](#7-evals) ·
[8 Security](#8-ai-security) ·
[9 Observability](#9-observability) ·
[10 Deployment](#10-deployment) ·
[11 Decisions](#11-decisions-and-tradeoffs) ·
[12 Not built](#12-deliberately-not-built)

## 1. Goals and constraints

An analyst's loop (write SQL, check it, chart it, explain it) takes hours per question. The
agent answers a plain-English business question end to end, and is built around one claim:
**it would rather say "I couldn't verify this" than give a wrong number.**

| Goal | How the design meets it |
|---|---|
| Correct on messy data | Business definitions in the prompt, retrieved notes, a critic that checks every result |
| Self-correcting | A cycle in the graph: a rejected step goes back to the planner with the reason |
| Provable | Frozen eval set, held-out set, a report for every run (bad ones are kept) |
| Safe with a hostile user or model | Tool permissions live in code; every layer holds if the one above it fails |
| Cheap | Free local model by default; hard caps on cost, calls and replans per question |

Constraints that shaped it: no paid model budget, a laptop-class machine, synthetic data only.

## 2. AI system design

```mermaid
flowchart TB
    U([User]) --> UI["Streamlit UI<br/>app/views"]
    UI -- "POST /ask + access token" --> API

    subgraph EDGE [Controller: app/controllers]
        API["FastAPI: size limit, token, validation,<br/>rate limit, daily budget, concurrency cap"]
    end

    API --> RT
    subgraph AGENT [Agent graph: app/services/agent]
        RT["Retriever<br/>(when USE_RAG=true)"] --> P[Planner]
        P -- plan --> E[Executor]
        E --> C[Critic]
        C -- "pass, more steps" --> E
        C -- "fail, budget left" --> P
        C -- "done, or budget spent" --> S[Synthesizer]
        P -- "decline / clarify" --> S
    end

    KB[("Knowledge notes<br/>app/services/rag")] --> RT
    E --> SQL["SQL tool + guard"] --> DB[("SQLite, read-only")]
    E --> PY["Python sandbox<br/>(separate process)"]
    E --> CH[Chart tool]
    E --> WEB["Web search<br/>(off without a key)"]
    AGENT <--> LLM["LLM router<br/>Ollama / Gemini / OpenAI"]
    S --> OG["Output guard<br/>masks emails and keys"] --> API
    AGENT -. masked traces .-> LS[LangSmith]
```

### One question, end to end

1. The API checks size, token, shape, rate, daily budget and free slots. No model has run yet.
2. The retriever (if on) picks the few knowledge notes that match the question.
3. The planner writes a typed plan of 1 to 6 tool steps, or declines, or asks one question.
4. The executor runs one step through a fixed tool. The critic checks the result.
5. On a failure, the planner gets every earlier attempt and the reason, and must produce a
   different plan. On success, the next step runs.
6. The synthesizer writes the answer from step results. Code checks every figure in it against
   those results, and attaches SQL, charts and sources.
7. The output guard masks emails and key-shaped strings, then the response is returned.

### Layers

The code is MVC plus a services layer. Dependencies point one way: views and controllers use
services, everything uses models, and models import nothing from the rest of the app.

| Layer | Folder | Holds |
|---|---|---|
| Models | `app/models/` | Plan, graph state, response, API request, chart spec, knowledge note. No I/O. |
| Views | `app/views/` | Streamlit: Ask page and eval dashboard |
| Controllers | `app/controllers/` | HTTP API and its settings |
| Services | `app/services/agent/` | Graph, nodes, prompts, LLM router, tracing, logging |
| | `app/services/rag/` | Knowledge notes and the retriever |
| | `app/services/tools/` | SQL, chart, web search |
| | `app/services/safety/` | SQL guard, sandbox, untrusted-text wrapping, redaction |
| Outside the app | `data/`, `evals/`, `tests/` | Dataset generator and answer key, eval harness, tests |

## 3. Backend

**API.** FastAPI with one real endpoint, `POST /ask`, plus `GET /health`. Checks run from
cheapest to most expensive, so abuse is refused before it costs anything:

| Order | Check | Refusal |
|---|---|---|
| 1 | Body at most 4 KB, counted while reading (covers chunked uploads) | 413 |
| 2 | Bearer token, when `API_ACCESS_TOKEN` is set (constant-time compare) | 401 |
| 3 | Strict schema: 1 to 1,000 characters, no extra fields, no coercion | 422 |
| 4 | Rate limit per client IP | 429 |
| 5 | Daily spend cap across all users (`API_DAILY_BUDGET_USD`) | 503 |
| 6 | Questions running at once (2 by default); extra ones are refused, not queued | 503 |

The request is synchronous. A question takes seconds on a cloud model and a minute or more
on a local one, and the concurrency cap keeps that bounded. A job queue with polling is the
next step if this ever needs more than a handful of users.

**Data.** SQLite, about 63k orders across 11 tables, generated from a fixed seed. The
generator's content hash is stored in the data card and checked during the Docker build, so
the shipped database is always the one the eval answers were computed from.

**State.** The API keeps nothing between requests except the rate-limit and budget counters,
which live in memory per process. That is correct for one replica and wrong for several
(section 10).

## 4. AI agent

A LangGraph `StateGraph` with a real cycle. Nodes only read state and return updates.

| Node | Model tier | Job | Can't do |
|---|---|---|---|
| Retriever | none | Pick knowledge notes for the question | Read anything but the shipped notes |
| Planner | cheap | Question + schema + definitions → `Plan` | Name a tool that isn't in the closed list |
| Executor | none | Run the step through its tool | Choose the tool; it's a table in code |
| Critic | rules, then cheap | Pass or fail the step, with a reason and a fix | Edit the result |
| Synthesizer | strong | Write the answer from verified results | Supply SQL or charts; code attaches those |

**Planning.** `Plan` is a strict Pydantic model. Each step carries exactly the payload its
tool needs. Invalid output is rejected with the reason and retried once, never repaired.

**Self-correction.** The critic runs free deterministic rules first: errors, empty or capped
results, NULL-dominated columns, impossible rates or counts, and SQL that filters one
spelling of a region when the schema has two. Only a step that passes gets a model check.
Repeating a failed plan is blocked by comparing plan fingerprints in code, so the loop can't
retry the same broken call.

**Number check.** A model can still miscopy a verified number: the first answer on the hosted
demo turned 1,783,489.61 into $1,178,489.61. `number_check.py` compares each figure in the
answer with the results, allowing rounding, units and simple arithmetic. A mismatch gets one
corrected try; after that, code shows the result itself instead of the model's text. Replayed
over the 39 distinct answers stored in the main eval reports, it raised no false alarm. It
doesn't check whole numbers up to 10, years or dates, or whether a figure is described correctly.

**Stopping.** At most 3 replans, 15 tool calls and $0.25 per question. When the budget runs
out, a fixed template lists what was tried. No model writes that message, so an unverified
number can't slip in.

## 5. LLM layer

One router (`llm.py`) resolves a tier to a model. Nodes ask for a tier, never a model name.

| Choice | Reason |
|---|---|
| Two tiers, `CHEAP_MODEL` and `STRONG_MODEL` | Planning and checking run several times per question; the answer is written once |
| Providers: Ollama, Groq, Gemini, OpenAI | Same code runs free on a laptop or on a hosted key |
| Structured output per provider | Tool calling for Ollama, Groq and OpenAI, native schema for Gemini. Measured: under Ollama's schema grammar the 4B model ran to its token cap; with tool calling it wrote a correct plan in about 150 tokens |
| Prompts are versioned files | `PROMPT_VERSION` is stored in every eval report, so results stay comparable |
| `$placeholder` templates | Braces in schemas or data can't be mistaken for template fields |
| Cost recorded per call | Each request and eval case reports its own tokens and dollars |

Provider quota errors become `RateLimited`, which the eval harness records as "not run"
instead of scoring as a failure.

## 6. RAG

**What is retrieved, and what isn't.** The company's *numbers* are never retrieved as text.
They always come from SQL, because an embedded row or a stale report can't be checked.
Retrieval covers the *knowledge needed to write correct SQL*: metric definitions, known
data-quality problems, and SQL patterns.

**Why add it when a glossary is already in the prompt?** The glossary holds the definitions
every question needs, and it has to stay short: the local model runs with a 6k to 8k token
context. Retrieval lets the knowledge grow without growing the prompt.

```mermaid
flowchart LR
    MD["knowledge/*.md<br/>reviewed in git"] --> CK["One note per heading"] --> IX["BM25 index<br/>in memory"]
    Q[Question] --> IX --> TOP["Top 3, minus weak matches,<br/>capped at 2,400 characters"]
    TOP --> PL[Planner and critic prompts]
    TOP --> SRC["`sources` in the response"]
```

| Part | Design |
|---|---|
| Corpus | `app/services/rag/knowledge/`: `metrics.md`, `data_quality.md`, `sql_patterns.md` |
| Chunking | One `##` heading is one note. They are written to stand alone, so nothing is split mid-idea |
| Index | BM25 in plain Python, built once per process. No vector database, no extra service, no extra model |
| Selection | Top 3; notes scoring far below the best match are dropped; no match returns nothing |
| Use | Same notes go to the planner and the critic, so both judge by the same definitions |
| Citations | Code returns the note ids and titles; the model can't invent a source |
| Failure | If the notes can't be loaded the app refuses to start, rather than answering without them |

**Why BM25 and not embeddings.** The corpus is a few dozen notes sharing vocabulary with the
questions, and it can carry synonyms in its own text ("also called"). Embeddings would need a
second model in memory next to the LLM. The retrieval eval (section 7) decides when that
changes: if recall falls below its gate as the corpus grows, the next step is adding
embeddings and fusing both rankings, behind the same `Retriever.search` interface.

**Rules for the corpus**, each enforced by a test:

- Definitions and methods only. No eval question, no eval SQL and no measured answer, for
  both the main and the held-out set.
- Every SQL example must run through the real SQL guard and return rows.
- Notes ship with the code and change by pull request. Nothing uploads to it at run time,
  which rules out poisoning the index through the app.

**Status: off by default (`USE_RAG=false`)** until a live eval shows it helps. That is the
project's rule for anything that changes behaviour: an earlier prompt nudge that looked
obviously useful cost one category 51 points when measured.

## 7. Evals

Two separate questions, two separate evals.

| | Answer eval (`evals/run_evals.py`) | Retrieval eval (`evals/retrieval.py`) |
|---|---|---|
| Asks | Is the final answer right? | Did the right note come back? |
| Cases | 30 frozen + 5 held out, written before the agent | Labelled questions with the notes they need |
| Metrics | Pass rate by category, steps, latency, cost, root cause of each failure | Hit rate at 3, recall at 3, mean reciprocal rank |
| Cost | Live model, about a minute per run locally | Free, offline, under a second |
| Runs | By hand; the report is committed | Every CI run, with a minimum score |

How the answer eval stays honest:

- **Frozen.** Case files are hash-locked. Expected values come from SQL that is re-run and
  compared. Each dirty-data case also carries a naive query that is required to fail.
- **Held out.** Five cases are never read while tuning.
- **Blind extraction.** The model that pulls numbers from the answer never sees the expected ones.
- **Repeated.** Three runs per case, because one run of a small model is noise.
- **Attributed.** Every failure gets one root cause, and critic mistakes are counted apart.

The rule for changing the agent: change one thing, run it, compare with
`evals/compare.py`, keep the report whichever way it goes. Current best is 60.5% on the free
4B model (README has the full table).

To decide on RAG:

```bash
uv run python -m evals.run_evals --rag --label rag-local
uv run python -m evals.compare evals/reports/2026-11-20_1145_no-nudge-local.json evals/reports/<rag report>.json
```

## 8. AI security

**Assume the model is compromised.** Prompt injection can't be reliably filtered, so nothing
depends on the model behaving. `tests/security/` scripts a hostile planner and checks that
the layers below still hold.

| Threat (OWASP LLM Top 10, 2025) | Defence |
|---|---|
| LLM01 Prompt injection: from the user, a database value, a web page or a critic's note | Untrusted text is wrapped and can't close its wrapper; tools are fixed in code; there is no write path to reach |
| LLM02 Sensitive information disclosure | Keys are `SecretStr` and never in prompts; the sandbox gets a clean environment; the output guard masks emails and keys in answers; traces are masked too |
| LLM03 Supply chain | Locked dependencies, pip-audit and Dependabot; secret scan in CI |
| LLM04 Data and model poisoning | Knowledge notes are versioned and reviewed; no run-time ingestion |
| LLM05 Improper output handling | Plans are validated; SQL is parsed, checked and regenerated; model text is shown as plain text, never markdown or HTML |
| LLM06 Excessive agency | Read-only everywhere; four tools; hard caps per question |
| LLM07 System prompt leakage | Prompts hold no secrets, so a leak costs nothing |
| LLM08 Vector and embedding weaknesses | One shared, public-to-the-app corpus with no per-user data; retrieved notes are neutralized like other text |
| LLM09 Misinformation | Critic, stated assumptions, exact SQL shown, no number when unverified |
| LLM10 Unbounded consumption | Body limit, rate limit, concurrency cap, per-question cost cap, daily budget, SQL and sandbox timeouts |

**SQL, four independent layers.** (1) AST guard: one SELECT, allowlisted tables, forced
LIMIT, and the query that runs is regenerated from the checked tree. (2) Connection opened
read-only. (3) SQLite authorizer denies anything but reads. (4) Timeout and value-size cap.
Tests bypass the first layer and check the others alone.

**Python.** Separate isolated process, no inherited environment, temporary folder, import
allowlist, an audit hook blocking network, processes and outside files, a 10-second limit,
and CPU and memory limits on Linux.

**Known gaps.** Customer *names* aren't masked, only emails and keys. The sandbox is a
process, not a container. The access token is one shared secret, not user accounts.

**Open advisories (checked 2026-12-31).** Two locked packages have known flaws with no fixed
release yet. The `Makefile` lists their advisory ids as accepted exceptions, so any other
advisory still fails CI. Remove them when fixed versions ship:

| Package | Flaw | Reachable here? |
|---|---|---|
| `orjson` 3.13.0 | Memory corruption when writing crafted lists; colliding keys when reading | Yes, when tracing is on: LangSmith uses it to send traces, which contain the user's question. Keep `LANGSMITH_TRACING=false` on a public deployment until it is fixed |
| `pillow` 13.0.0 | Crash in `ImageMath` integer division | No: nothing here uses `ImageMath` or opens user images |

## 9. Observability

- **Logs:** structured JSON with a request id. Counts and outcomes, never rows or keys.
- **Traces:** LangSmith, optional. Every node, tool call, retry and cost, masked before it
  leaves the process. The response carries the trace id.
- **In the product:** "How I got here" shows the plan, the SQL that ran, notes used,
  abandoned attempts and every critic verdict. The dashboard shows eval history.

## 10. Deployment

There are two ways to run it in public, for different needs.

| | Free demo | Container stack |
|---|---|---|
| Runs on | Streamlit Community Cloud, from `hosted/streamlit_app.py` | Any container host (`render.yaml` for Render) |
| Shape | One process: UI and agent together | UI and API as separate containers |
| Model | Groq's free plan | Any cloud key, or an Ollama server |
| Limits enforced by | `DemoGate`: per visit, per day, one at a time | The API: token, rate limit, daily budget |
| Good for | A portfolio link | Other programs calling `/ask`, or real traffic |

### Free demo

```mermaid
flowchart LR
    V([Visitor]) -- HTTPS --> ST["Streamlit Community Cloud<br/>UI + DemoGate + agent + SQLite"]
    ST --> G1["Groq gpt-oss-120b<br/>plans and checks"]
    ST --> G2["Groq gpt-oss-20b<br/>writes the answer"]
    GH["GitHub main"] -- "redeploys on push" --> ST
```

- **Database:** not in git. It is generated on first start, and the app refuses to serve it if
  its content hash differs from the data card.
- **Limits are in the entry point,** so a public deployment can't forget them. The visit limit
  is a courtesy (reloading resets it). The daily limit and one-at-a-time rule are the real ones.
- **Model split:** Groq's limits apply per model, so using two doubles the allowance. The larger
  one plans, because planning is where most eval failures come from.
- **Key exposure:** the Groq key sits in the same process as the agent, unlike the container
  stack. The sandbox gets a clean environment and can't open files outside its folder, and the
  output guard masks key-shaped text. Use a key made only for this demo.
- **Local stays private:** the root config binds to `localhost`. Only `hosted/.streamlit/`
  listens beyond the machine.

### Container stack

One Docker image, two containers. The UI holds no model keys.

```mermaid
flowchart LR
    V([Visitor]) -- HTTPS --> UI["UI container<br/>Streamlit"]
    UI -- "HTTPS + access token" --> API["API container<br/>FastAPI + agent + SQLite"]
    API --> M["Model<br/>cloud key or Ollama server"]
    API -. optional .-> LS[LangSmith]
    GH["GitHub Actions<br/>lint, types, security, tests, image check"] -- "merge to main" --> HOST[Host builds the image] --> UI & API
```

**Image.** Slim base, locked dependencies, non-root user, code and database owned by root and
read-only. No secrets inside. Compose adds a read-only filesystem and drops all capabilities.

**CI gates.** Lint, types, bandit, pip-audit, tests, the retrieval gate, a secret scan, and an
image job that builds the image, starts it and calls `/health` and `/ask`.

**Hosting.** [`render.yaml`](render.yaml) describes both services for Render. The same image
runs on any container host. The owner has to supply two things:

| Decision | Options |
|---|---|
| A model the server can reach | A cloud key **with a monthly cap set at the provider**, or an Ollama server (4B needs about 4 GB of RAM and is slow on CPU) |
| A host account | Render's paid plan as configured, or any other container host. Render's free plan (0.1 CPU) is too slow for the sandbox |

**Before it is public:**

1. Set `API_ACCESS_TOKEN` to the same long random value on both services. CORS only
   restrains browsers; without a token anyone can call the API directly.
2. Keep model keys in the host's secret store, on the API service only.
3. Set `API_CORS_ORIGINS` to the UI's URL, `API_DOCS=false`, and a daily budget you accept.
4. Leave `LANGSMITH_TRACING=false` until the `orjson` advisory in section 8 is fixed.
5. Set the provider's own monthly cap. The app's daily budget resets on restart, so it is a
   second line, not the only one.

**Limits per visitor.** Behind a host's proxy, the UI may see the proxy's address instead of
the visitor's, and then all visitors share one rate limit. That fails safe (too strict).

**Scaling path**, only when needed: Redis for the rate limit and budget, then a job queue for
long questions, then Postgres with a SELECT-only role. The agent itself is already stateless.

**Rollback.** Redeploy the previous commit. There are no migrations; the database is rebuilt
from its seed in the image.

## 11. Decisions and tradeoffs

| Decision | Instead of | Because | Cost |
|---|---|---|---|
| Plan, then execute step by step | A free ReAct loop | The plan can be validated, shown and compared with failed ones | Less flexible mid-plan |
| Rules before a model critic | Model critic only | Free, deterministic and catches most failures | Rules need upkeep |
| SQLite | Postgres | Zero setup, strong read-only guarantees, reproducible evals | One node; SQLite dialect only |
| Subprocess sandbox | Docker or E2B per run | Works offline and on Windows | Weaker isolation |
| BM25 | Embeddings and a vector store | Small corpus, no extra model in memory | Misses paraphrases with no shared words |
| Refuse when busy | Queue | Predictable load and cost | The user has to retry |
| Free 4B model by default | A paid model | $0, and evals show what the design adds | Multi-step questions fail (0 of 21 runs) |

## 12. Deliberately not built

- **Conversation memory.** Each question stands alone, which keeps evals meaningful.
- **Fine-tuning.** No budget, and the failures are mostly planning depth, not style.
- **Multiple cooperating agents.** One graph with four roles is easier to test and debug.
- **User accounts.** The demo has one shared dataset with nothing private in it.
