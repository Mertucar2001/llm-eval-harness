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

## Status: Phase 3 of 4

| Phase | Scope |
|---|---|
| 1 | Offline skeleton: fake adapter, config, runner, `--dry-run` end-to-end |
| 2 | Real provider adapters (Groq, OpenRouter) + SQLite persistence + real cost/latency + response caching |
| **3 (this)** | Third model (OpenRouter/Gemma) + scorer implementing the ground-truth rules above + consistency (`n_runs` > 1) |
| 4 | FastAPI + dashboard |

Phase 1 made **zero network calls** - everything ran against a
deterministic, heuristic-based `FakeAdapter` so the pipeline's shape could
be built and tested for free before any provider integration or API key
existed. `--dry-run` still does exactly that and stays fully supported.

Phase 2 added two real, free-tier adapters (Groq, OpenRouter) behind the
same `BaseAdapter` interface, SQLite persistence of every call, real
provider-reported token counts/cost/latency, disk-based response caching so
re-runs don't re-spend, retries with backoff, per-provider rate limiting,
and a pre-run cost preview + confirmation gate with a hard budget cap.

Phase 3 adds a third model - `google/gemma-4-31b-it:free` on OpenRouter,
alongside `openai/gpt-oss-20b:free` (a reasoning model) and Groq's
Llama-3.3-70b (non-reasoning, different provider) - deliberately chosen to
make the accuracy/cost/latency spread interesting. It also builds
`src/scoring/`: the graded core implementing every locked ground-truth rule
above (part_number normalization, brand-trap handling, condition/language
as real F1 classes including `unknown`), JSON/schema validity tracked
separately from field accuracy, easy/hard and per-tag breakdowns, and
consistency across repeated runs (agreement + correct-K-of-N stability).
`src/analysis.py` aggregates all of it into the headline trade-off table.
The dashboard is still not built.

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
│   ├── scoring/
│   │   ├── rules.py           # normalization, field comparison, easy/hard split
│   │   ├── validation.py      # JSON/schema validity, tracked as its own metric
│   │   ├── metrics.py         # generic multiclass F1, accuracy, percentile
│   │   ├── consistency.py     # agreement + correct-K-of-N across repeated runs
│   │   └── scorer.py          # ties it together: SQLite rows + dataset -> per-model metrics
│   ├── runner.py             # loads config + dataset, drives adapters, cache, store, cost, budget
│   ├── cache.py              # disk-based response cache
│   ├── cost.py               # token counts -> $ using pricing.yaml
│   ├── store.py               # SQLite persistence of every call
│   ├── analysis.py            # scored results -> trade-off table
│   └── api.py                  # Phase 4
├── dashboard/                  # Phase 4
├── scripts/
│   ├── run_benchmark.py      # CLI entrypoint: runs models, persists, caches
│   └── analyze.py            # CLI entrypoint: scores stored rows, prints trade-off table
└── tests/
```

## Running it (Phase 3)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Offline smoke test, no keys needed, no network:
python scripts/run_benchmark.py --config config/config.yaml --dry-run

# Real run (Groq + OpenRouter): copy .env.example to .env, fill in your keys, then:
python scripts/run_benchmark.py --config config/config.yaml

# Score whatever's in the DB and print the trade-off table:
python scripts/analyze.py --config config/config.yaml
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
- **Rate limiters are keyed by adapter TYPE, not by model_name.** Phase 3
  puts two models (`openrouter_gpt_oss`, `openrouter_gemma`) on the same
  `openrouter` adapter type - they correctly share one rate limiter (and
  one real req/min budget), not one each.
- **`run_index` is part of the cache key.** Without it, re-running the same
  config for `n_runs > 1` would replay run 0's cached answer for every
  run_index, silently collapsing "3 independent samples" into "1 sample
  x 3" and making every model look perfectly (and falsely) consistent.
- **Invalid JSON is excluded from field-accuracy denominators, not scored
  as all-wrong.** `json_validity_rate` tracks format failures on their own;
  blending them into per-field accuracy would double-penalize the same
  failure and hide whether a low field score means "wrong extraction" or
  "didn't return parseable output" - two very different problems with
  different fixes.
- **`unknown` is a first-class value in F1, not a fallback bucket** - for
  both `condition` and `brand`. A model that defaults to "new" or
  hallucinates a brand instead of admitting `unknown` is measurably
  penalized via that class's precision/recall, not just averaged away.

### Observations from the Phase 3 validation run

- The dataset's ground truth writes the brand as `"Mann Filter"` (space);
  the listing text itself says `"Mann-Filter"` (hyphen). The locked rules
  only specify case-insensitive + trimmed matching for brand, not
  hyphen/space equivalence, so a model that faithfully copies the listing's
  own spelling scores as wrong on that field. This is a genuine dataset/
  rule ambiguity worth a decision, not a scoring bug - flagged rather than
  silently patched.
- `google/gemma-4-31b-it:free` on OpenRouter returned persistent `HTTP 429
  Provider returned error` responses during validation (~1/9 calls
  succeeded, reproduced across two separate attempts) - looks like a
  free-tier backend capacity issue on OpenRouter's side for that specific
  model right now, not a bug in the retry/backoff logic (which correctly
  retried, then stored clean error rows instead of crashing).
