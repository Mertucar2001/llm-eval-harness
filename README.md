# LLM Evaluation Harness

A system that runs one well-defined task against multiple LLMs from
different providers and produces a rigorous, reproducible comparison
across **accuracy, cost, latency, and consistency** — then interprets the
results the way an engineer would when actually choosing a model for
production.

**Core thesis:** the "best" model is rarely the smartest one — it's the
best point on the accuracy/cost/latency/reliability trade-off curve for a
given task.

## The task

Structured extraction from spare-part listings (German / Turkish /
English, sometimes mixed). Given a free-text automotive/industrial
spare-part listing, the model must return strict JSON:

| field | notes |
|---|---|
| `category` | part type, in English |
| `brand` | the **part's** brand, not the vehicle's |
| `part_number` | verbatim, or `null` if absent |
| `condition` | `new` / `used` / `unknown` |
| `language` | `tr` / `de` / `en` |

This task looks easy and isn't: it's full of realistic traps a model
(and a naive scorer) will fall into if not handled deliberately.

### Ground-truth rules (drive the scorer)

1. **part_number normalization** — strip internal spaces, preserve
   `.` `/` `-`. `"3000 990 073"` → `"3000990073"`; `"W712/75"` stays as is.
2. **language tie-break** — if evenly mixed, use the language of the
   primary category term.
3. **condition "new"** — no signs of installation, even if the box has
   been opened (real trade practice: no mounting traces = new).
4. **condition "used"** — implicit trade jargon counts, e.g.
   "çıkma/sökme" (pulled), "temiz" (used-but-clean).
5. **condition "unknown"** — no clear signal → `unknown`, and the scorer
   must penalize a model that hallucinates `new` instead. `unknown` is
   its own class in per-field F1, not a fallback bucket.
6. **difficulty split** — `hard` if tagged with any of: `brand_trap`,
   `multilingual`, `missing_field`, `no_partnumber`, `noisy_format`,
   `ambiguous`. Otherwise `easy`.
7. **brand trap** — vehicle brands (BMW, Audi, Mercedes, VW, Opel, Ford,
   Fiat, ...) are never the part brand. Part brands: Bosch, NGK, Febi
   Bilstein, Sachs, Valeo, Mahle, Brembo, Mann Filter, Continental,
   Hella, TRW, SKF. `"X muadili"` ("equivalent to X") means X is a
   compatibility reference, not the brand.

## Status: Phase 2 of 4

| Phase | Scope |
|---|---|
| 1 | Offline skeleton: fake adapter, config, runner, `--dry-run` end-to-end |
| **2 (this)** | Real provider adapters (Groq, OpenRouter) + SQLite persistence + real cost/latency + response caching |
| 3 | Scorer implementing the ground-truth rules above + consistency (`n_runs` > 1) |
| 4 | FastAPI + dashboard |

Phase 1 made **zero network calls** - everything ran against a
deterministic, heuristic-based `FakeAdapter` so the pipeline's shape could
be built and tested for free before any provider integration or API key
existed. `--dry-run` still does exactly that and stays fully supported.

Phase 2 adds two real, free-tier adapters (Groq, OpenRouter) behind the
same `BaseAdapter` interface, SQLite persistence of every call, real
provider-reported token counts/cost/latency, disk-based response caching so
re-runs don't re-spend, retries with backoff, per-provider rate limiting,
and a pre-run cost preview + confirmation gate with a hard budget cap.
Scoring (accuracy) and the dashboard are still not built.

## Project layout

```
llm-eval-harness/
├── config/
│   ├── config.yaml          # task, dataset, providers/models, n_runs, cache, store, budget, retries
│   └── pricing.yaml         # per-model $/1M-token pricing, keyed by model id
├── data/tasks/
│   └── parts_extraction.jsonl
├── src/
│   ├── adapters/
│   │   ├── base.py                  # adapter interface every provider implements
│   │   ├── fake_adapter.py          # offline, deterministic, no network
│   │   ├── openai_compatible.py     # shared HTTP/retry logic for OpenAI-wire-format providers
│   │   ├── groq_adapter.py          # Groq (free tier)
│   │   └── openrouter_adapter.py    # OpenRouter (free `:free` models)
│   ├── tasks/
│   │   └── parts_extraction.py   # prompt template + pydantic output schema
│   ├── scoring/              # Phase 3
│   ├── runner.py             # loads config + dataset, drives adapters, cache, store, cost, budget
│   ├── cache.py              # disk-based response cache
│   ├── cost.py               # token counts -> $ using pricing.yaml
│   ├── store.py               # SQLite persistence of every call
│   ├── analysis.py            # Phase 3+
│   └── api.py                  # Phase 4
├── dashboard/                  # Phase 4
├── scripts/run_benchmark.py    # CLI entrypoint
└── tests/
```

## Running it (Phase 2)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Offline smoke test, no keys needed, no network:
python scripts/run_benchmark.py --config config/config.yaml --dry-run

# Real run (Groq + OpenRouter): copy .env.example to .env, fill in your keys, then:
python scripts/run_benchmark.py --config config/config.yaml
```

`--dry-run` forces every configured model to use the fake adapter,
guaranteeing no network calls regardless of what `config.yaml` lists. It
stays useful going forward as a way to smoke-test a config change without
spending API budget.

A real (non-dry-run) invocation prints a cost/call-count preview and asks
for confirmation before spending anything - pass `--yes` to skip the
prompt, and `--no-cache` to bypass the response cache and force fresh
network calls.

Run the test suite:

```powershell
pytest
```

## Design decisions worth flagging

- **Adapters are the only seam.** `src/runner.py` talks exclusively to
  `BaseAdapter.generate()`. Groq and OpenRouter are both OpenAI-compatible
  APIs, so `src/adapters/openai_compatible.py` holds the shared HTTP/retry
  logic once; the two provider files just supply base_url/model/docs-hint.
- **The fake adapter is deliberately fallible.** It doesn't reliably
  resist the brand trap and doesn't normalize part numbers — it mimics a
  mediocre real model so Phase 3's scorer has genuine mistakes to catch,
  instead of a rubber-stamp pipeline that always looks correct.
- **Every call is persisted, success or failure.** A failed call (bad model
  id, exhausted retries) is written to SQLite with the `error` column set,
  not raised past the runner - one bad call can't kill the whole run.
- **Rate limiting is sequential, not concurrent.** `concurrency.max_concurrent`
  in config.yaml is a reserved knob; Phase 2 runs strictly one call at a
  time with a per-provider minimum interval. Correct and simple beats fast
  for a benchmark this small on free tiers already capped at ~20 req/min.
- **Cache key is content-addressed.** `(provider, model, temperature,
  max_tokens, prompt, input_text)` hashed to one JSON file per unique call -
  a re-run of the same config never re-spends.
- **Everything config-driven.** Task name, dataset path, provider/model
  list, generation params, cache/store paths, budget cap, and retry policy
  all come from `config/config.yaml`; nothing behavioral is hardcoded in
  `src/`.
