# LLM Evaluation Harness

A system that answers a question every team building on top of an LLM
eventually has to answer for real, with a budget attached: **which model
should we actually use for this task?** It runs one well-defined extraction
task against seven models — three free, three paid, one deliberately fake
baseline — and measures accuracy, cost, latency, and run-to-run consistency
together, rather than accuracy alone.

**Core thesis:** the "best" model is rarely the smartest one — it's the
best point on the accuracy/cost/latency/consistency trade-off curve for a
given task. This harness exists to find that point with real numbers
instead of a vendor's marketing page.

## TL;DR — Why this matters

Picking the wrong LLM for a production feature is a silent, recurring cost:
teams routinely reach for the biggest, most expensive model by default, then
pay 5–8x more per call — sometimes forever — for accuracy the task never
actually needed. This project is the tooling and the reasoning that catches
that mistake *before* it ships, by measuring accuracy, real cost, latency, and
consistency together for a specific task instead of trusting a leaderboard.

On this task, measuring instead of guessing surfaced decisions worth real money:
- **The model with the cheapest sticker price (Gemini Flash) turned out to be
  the single most expensive one in practice** — it quietly emits ~13x more
  output tokens per call, costing more than Claude Opus while scoring lower. A
  team that picked it "to save money" would have overpaid on every call.
- **The right choice for the target use case was Claude Haiku, not the
  top-accuracy Opus** — delivering 100% consistency at **5.7x lower cost per
  call**, because the task's real constraint was reliability, not peak accuracy.
  At production volume, that single decision is the difference between a feature
  that pays for itself and one that bleeds budget.

The takeaway: model selection is a cost-and-risk engineering decision, not a
leaderboard lookup. Getting it right at the planning stage — the way this
harness does — is the difference between an AI feature that's profitable and one
that quietly loses money at scale.

## The task

Structured extraction from free-text automotive/industrial spare-part
listings (German / Turkish / English, sometimes mixed within one listing).
The task is grounded in a real problem: my family runs an auto-parts
workshop, and I separately built its inventory system, **Mertory**. Parts
get listed and described in free text — by staff, by suppliers, sometimes
copy-pasted from an old paper ledger — and turning that into a structured
inventory record today means someone typing the same five fields by hand,
every time. This harness is the evaluation step before deciding which
model (if any) should do that extraction inside Mertory.

Given a listing, the model must return strict JSON:

| field | notes |
|---|---|
| `category` | part type, in English |
| `brand` | the **part's** brand, not the vehicle's |
| `part_number` | verbatim, or `null` if absent |
| `condition` | `new` / `used` / `unknown` |
| `language` | `tr` / `de` / `en` |

This task looks easy and isn't. The 33-example dataset is deliberately
hard and human-verified, not generated: multilingual listings, brand-traps
(a vehicle brand mentioned to say what the part *fits*, which is not the
part's own brand), missing fields, and real trade jargon a model has no
reason to know unless it's actually good at the task — "çıkma" / "sökme"
(pulled/used), "temiz" (used but clean), "muadili" (equivalent-to, i.e. a
compatibility reference, not the brand). 23 of the 33 examples are tagged
`hard` by at least one of these traps; 10 are `easy`.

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

## Methodology

Measuring "which model is best" honestly takes more than one accuracy
number:

- **Per-field accuracy AND multiclass F1**, with `unknown` treated as a
  real class (for `condition` and `brand`) rather than a fallback bucket —
  a model that guesses `"new"` instead of admitting it doesn't know is
  measurably penalized via that class's precision/recall, not just
  averaged away.
- **JSON validity tracked as its own metric**, separate from field
  accuracy. A model that returns unparseable or off-schema output failed
  in a specific, trackable way — it's excluded from field-accuracy
  denominators rather than scored as wrong-on-every-field, which would
  double-penalize the same failure and hide whether a low score means
  "extracted wrong" or "didn't return usable output" (two different
  problems with different fixes).
- **N=3 consistency runs per example**, measuring agreement (did every run
  produce the same normalized extraction?) and correct-K-of-3 stability
  (distinguishing "right 3/3" from "right 2/3"). This only means anything
  if repeat runs actually re-sample the model: `run_index` is part of the
  response-cache key specifically so a cached re-run replays that run's
  own prior call, never a different run's answer — without it, "3
  independent samples" silently collapses into "1 sample x 3" and every
  model looks perfectly, falsely consistent.
- **p50 AND p95 latency**, not just a mean — the tail is where a
  reasoning model's occasional long trace shows up.
- **Easy vs. hard accuracy split** and a **per-tag breakdown**, so a
  strong overall number can't hide that a model is only strong on the
  easy third of the distribution.
- **Honest handling of insufficient data.** A model whose backend fails on
  most of its scheduled calls doesn't get its few surviving calls
  reported as a normal-looking percentage — `aggregate_model_metrics`
  flags it (`insufficient_data`) and every table renders that as an
  explicit marker, never a misleadingly precise number sitting next to a
  fully-sampled model's.

## Results

Full trade-off table, 33 examples × 3 runs per model (`results/runs.db`,
scored via `python scripts/analyze.py`):

| model | n | json_valid | overall_acc | easy_acc | hard_acc | consistency | cost/1k calls | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|
| fake (baseline) | 99 | 100.0% | 15.2% | 30.0% | 8.7% | 100.0% | $0.0000 | 316ms | 321ms |
| groq — Llama-3.3-70B | 99 | 100.0% | 49.5% | 63.3% | 43.5% | 97.0% | $0.0000 | 919ms | 1778ms |
| gpt-oss-20b (reasoning) | 99 | 100.0% | 56.6% | 70.0% | 50.7% | 87.9% | $0.0000 | 12173ms | 25964ms |
| Claude Haiku 4.5 | 99 | 100.0% | 63.6% | 90.0% | 52.2% | **100.0%** | $0.7643 | 1536ms | 2317ms |
| Gemini 3.5 Flash | 99 | 94.9% | 71.3% | 80.0% | 67.2% | 93.9% | **$6.1258** | 3929ms | 5665ms |
| **Claude Opus 4.8** | 99 | 100.0% | **74.7%** | 80.0% | **72.5%** | 87.9% | $4.3157 | 1867ms | 3125ms |
| gemma-4-31b | 99 | — | **insufficient data** | — | — | — | $0.0000 | 2634ms | 3020ms |

*(gemma: only 24/99 calls got a real response — see [Reliability
finding](#reliability-finding-a-free-model-that-stayed-unusable) below.
`fake` is a deliberately fallible offline baseline, not a real model —
kept in the table as a sanity floor, not a competitor.)*

![Dashboard: trade-off table and cost-vs-accuracy scatter](dashboard/screenshots/dashboard-overview.png)
![Dashboard: latency spread and per-tag accuracy, showing where each model breaks by trap tag](dashboard/screenshots/dashboard-charts.png)
![Dashboard: failure drill-down](dashboard/screenshots/dashboard-drilldown.png)

### Headline findings

**Gemini 3.5 Flash has the lowest sticker price and the highest real
cost.** At $1.50/$9.00 per million input/output tokens it looks like the
cheap option next to Opus's $5/$25 — but it averages **~608 output tokens
per call**, against Opus's ~47 and Haiku's ~58 (it isn't running with any
"thinking" parameter enabled; that verbosity is its default behavior on
this task). Net result: **$6.13 per 1k calls, more than Opus's $4.32** —
the single most expensive model in the table, on paper the cheapest.
That's invisible on a pricing page and only shows up by measuring real
token usage per call, which is the entire reason `cost_per_1k_calls` is
computed from actual `output_tokens`, not a sticker price.

**The best free reasoning model is the slowest model by a wide margin, and
less consistent than a paid non-reasoning one.** `gpt-oss-20b` is the most
accurate of the four free/baseline options (56.6%) but its p50 latency
(12.2s) is **over 13x groq's (0.9s)**, nearly 15x at p95 — and its 87.9%
run-to-run agreement is *lower* than Claude Haiku's 100.0%, despite Haiku
costing money and gpt-oss costing nothing. Free and reasoning-capable
doesn't mean free of trade-offs.

**Paid models are meaningfully better on the hard/trap examples, but the
gap is smaller than the price gap — and price and capability aren't even
consistently ordered.** On `brand_trap` specifically (the tag this task
was designed around), the free models score 42.1–52.6%; Haiku/Opus/Gemini
Flash score 57.9–71.9%. But going from Haiku to Opus costs **5.65x more
per call for +11.1 accuracy points** — and Gemini Flash is flatly
*dominated* by Opus: it costs **1.42x more than Opus** ($6.13 vs. $4.32,
for the token-usage reason above) while scoring *lower* on overall
accuracy (71.3% vs. 74.7%) and on hard/brand_trap (67.2%/69.2% vs.
72.5%/71.9%). There is no scenario in this table where Gemini Flash is the
right choice over Opus on either axis.

## Engineering recommendation

If I were wiring extraction into Mertory today, **I would choose Claude
Haiku 4.5** — not Opus, despite Opus having the highest raw accuracy in
the table.

The reasoning: Mertory is a human-in-the-loop inventory tool, not an
autonomous pipeline — staff review the pre-filled record before it's
saved, so extraction accuracy only has to be "good enough to save typing,"
not perfect. What accuracy *can't* fix is trust: if the same listing text
produces a different structured record on a re-run (someone re-imports a
CSV, retries after a network blip), staff stop trusting the tool and go
back to typing everything by hand. That's a consistency problem, not an
accuracy problem, and it's the one metric where Haiku actually wins
outright: **100.0% run-to-run agreement**, versus Opus's 87.9% and Gemini
Flash's 93.9%. Haiku also costs **5.7x less than Opus** per call ($0.76
vs. $4.32 per 1k) for an accuracy gap (63.6% vs. 74.7%) that a review step
absorbs.

Paying 5.7x more for +11 points of accuracy I don't strictly need — while
getting *worse* consistency in return — would be the wrong trade for this
task. It would be the right trade for a task with no human review step,
where a wrong-but-confident answer ships directly to a customer or a
database with no second pair of eyes; that's not Mertory's shape. The
"best" model is the one that fits the task's actual constraints, not the
one at the top of the accuracy column.

## Reliability finding: a free model that stayed unusable

`google/gemma-4-31b-it:free` on OpenRouter returned persistent `HTTP 429
Provider returned error` responses across the full n_runs=3 pass — only
**24 of 99** calls ever succeeded, reproduced across five separate
invocations spanning two different days, **including a dedicated retry
pass after adding paid OpenRouter credit specifically to rule out an
account-level daily cap**. That ruled out "our own budget" as the cause:
the errors are a capacity issue with that specific free model's backend on
OpenRouter's side, not our pacing, retries, or account limits — `gpt-oss`
and Groq's Llama-3.3, run identically over the same window, both landed at
zero errors.

This is reported as a finding, not hidden as a data gap:
**a free-tier model can be too unreliable to put in production regardless
of account balance.** The harness reflects that rather than papering over
it — gemma's 24 surviving calls would otherwise average out to a
misleadingly clean-looking number sitting next to six fully-sampled
models; instead every view (table, dashboard, API) renders it as an
explicit `insufficient_data` flag.

## Limitations & future work

- **33 examples is small.** These findings are directional — real,
  reproducible, worth acting on — but not statistically robust the way a
  few thousand examples would be. A single ambiguous example can move a
  per-tag percentage by several points.
- **No LLM-as-judge.** Scoring is exact-match after normalization, which
  is strict and unambiguous but can penalize a semantically-correct answer
  that's formatted differently than the locked ground truth (see the
  `"Mann-Filter"` vs. `"Mann Filter"` case documented below) — the
  trade-off chosen deliberately, since a judge model adds its own cost,
  latency, and failure modes to a harness that's supposed to be measuring
  those things, not adding more of them.
- **A `refurbished` condition class was scoped out.** Real listings
  sometimes describe a part as `revizyonlu` / `muayyer` (overhauled/
  reconditioned) — a real fourth state between "new" and "used" that the
  current three-class schema collapses into "used." Adding it needs a
  larger, class-balanced dataset than 33 examples can support; noted here
  rather than added as an unvalidated fourth class.
- **Consistency was measured at the configured default temperature only**
  (`0.0`). Whether these agreement numbers hold at a higher temperature —
  relevant if a future integration wants more varied phrasing in some
  other field — is untested.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Offline smoke test - no keys needed, no network, zero cost:
python scripts/run_benchmark.py --config config/config.yaml --dry-run

# Real run: copy .env.example to .env, fill in GROQ_API_KEY / OPENROUTER_API_KEY, then:
python scripts/run_benchmark.py --config config/config.yaml

# Score whatever's in the DB and print the trade-off table:
python scripts/analyze.py --config config/config.yaml

# Dashboard - one command runs the API + serves the frontend:
uvicorn src.api:app --reload
# then open http://127.0.0.1:8000/
```

Before spending anything, a non-dry-run invocation prints a cost/call-count
preview (calls × avg tokens × `config/pricing.yaml` prices) and asks for
confirmation — pass `--yes` to skip the prompt, `--no-cache` to force fresh
network calls. `config.yaml`'s `budget.max_usd` is a hard cap: if the next
call would push cumulative spend over it, the run halts gracefully and
keeps every row already written, rather than crashing or overspending.

`--dry-run` forces every configured model — free or paid — through the
offline `FakeAdapter`, and its response cache is **physically separate**
from the real cache (`.cache/fake/` vs. `.cache/`), not just a different
key: a dry run's fake output can never land in — or silently overwrite —
a file a real call would also read from, even though both compute the
exact same cache key inputs (same `model_id`, same prompt). This was a
real incident during development (documented in `src/runner.py`), not a
hypothetical.

Run the test suite:

```powershell
pytest
```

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
│   │   └── openrouter_adapter.py    # OpenRouter (free + paid models, same adapter class)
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
│   └── api.py                  # FastAPI layer exposing scoring/analysis as JSON for the dashboard
├── dashboard/                  # vanilla JS + Bootstrap 5, hand-rolled SVG charts, no build step
├── scripts/
│   ├── run_benchmark.py      # CLI entrypoint: runs models, persists, caches
│   └── analyze.py            # CLI entrypoint: scores stored rows, prints trade-off table
└── tests/
```

## Design decisions & lessons learned

- **Adapters are the only seam.** `src/runner.py` talks exclusively to
  `BaseAdapter.generate()`. Groq and OpenRouter are both OpenAI-compatible
  APIs, so `src/adapters/openai_compatible.py` holds the shared HTTP/retry
  logic once; the provider files just supply base_url/model/docs-hint. All
  seven models — free and paid — share this same seam; adding a paid
  model was a config change, not a code change.
- **The fake adapter is deliberately fallible.** It doesn't reliably
  resist the brand trap and doesn't normalize part numbers — it mimics a
  mediocre real model so the scorer has genuine mistakes to catch, instead
  of a rubber-stamp pipeline that always looks correct.
- **Every call is persisted, success or failure.** A failed call (bad
  model id, exhausted retries) is written to SQLite with the `error`
  column set, not raised past the runner — one bad call can't kill the
  whole run, which is what let gemma's failures accumulate into a finding
  instead of a crash.
- **Model ids and prices are never guessed.** Every OpenRouter model id in
  this project (free and paid) was confirmed against the live
  `openrouter.ai/api/v1/models` endpoint before being added to config -
  wrong ids 404 loudly rather than silently falling back to something
  else, and pricing is pulled from that same endpoint, not estimated.
- **Cache key is content-addressed** — `(provider, model, temperature,
  max_tokens, prompt, input_text, run_index)` hashed to one JSON file — so
  a re-run of the same config never re-spends, and `run_index` being part
  of that key is what makes `n_runs=3` measure independent samples instead
  of replaying run 0's answer three times.
- **Fake-adapter traffic gets a physically separate cache directory**,
  not just a different key field. `--dry-run` forces every model through
  `FakeAdapter`, but resolves the same real `model_id` a genuine call
  would use — so a dry run's fake output computes the *identical* cache
  key a real call would. This collided in practice once (75 real cached
  responses got silently overwritten with fake ones during dashboard
  testing and had to be hand-recovered) before being fixed by directory
  separation rather than a key change, specifically to avoid invalidating
  the entire existing real cache on top of fixing the bug.
- **`--dry-run`'s "zero cost" guarantee is enforced at the cost
  calculation, not assumed.** Once a configured model's real id had
  nonzero pricing (Phase 5), a naive dry run would price FakeAdapter's
  invented token counts against that real rate — cost accounting now
  explicitly zeroes any call FakeAdapter actually answered, regardless of
  which model_id it's pretending to be.
- **The dashboard sources each model from its own latest run, not one
  global "latest run."** The three paid models were benchmarked in a
  separate invocation from the original four; a single global "most
  recent run_id" would have silently dropped every model not touched by
  that last invocation from every dashboard view.
- **Invalid JSON is excluded from field-accuracy denominators, not scored
  as all-wrong**, and a markdown code fence around otherwise-valid JSON
  (Claude Haiku wraps every response in one, despite the prompt saying not
  to) is stripped before parsing rather than scored as a total failure —
  `json_validity_rate` exists to track genuine format failures on their
  own, not to be triggered by a cosmetic wrapper.
- **`unknown` is a first-class value in F1, not a fallback bucket** — for
  both `condition` and `brand`. A model that defaults to "new" or
  hallucinates a brand instead of admitting `unknown` is measurably
  penalized via that class's precision/recall, not just averaged away.

### A dataset/rule ambiguity, flagged rather than silently patched

The dataset's ground truth writes the brand as `"Mann Filter"` (space);
the listing text itself says `"Mann-Filter"` (hyphen). The locked rules
only specify case-insensitive + trimmed matching for brand, not
hyphen/space equivalence, so a model that faithfully copies the listing's
own spelling would otherwise score as wrong on that field for reproducing
the source text correctly. Brand normalization now treats hyphen and space
as equivalent — a real decision about what "correct" means for this field,
documented here rather than silently baked into the scorer.
