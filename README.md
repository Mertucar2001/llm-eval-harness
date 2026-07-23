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

## Status: Phase 1 of 5

| Phase | Scope |
|---|---|
| **1 (this)** | Offline skeleton: fake adapter, config, runner, `--dry-run` end-to-end |
| 2 | Real provider adapters + scorer implementing the rules above |
| 3 | SQLite persistence |
| 4 | Cost/latency/consistency analysis |
| 5 | FastAPI + dashboard |

Phase 1 makes **zero network calls**. Everything runs against a
deterministic, heuristic-based `FakeAdapter` so the pipeline's shape can
be built and tested for free before any provider integration or API key
exists.

## Project layout

```
llm-eval-harness/
├── config/
│   ├── config.yaml          # task, dataset, models, n_runs, output — nothing hardcoded in code
│   └── pricing.yaml         # per-token pricing (Phase 3+)
├── data/tasks/
│   └── parts_extraction.jsonl
├── src/
│   ├── adapters/
│   │   ├── base.py          # adapter interface every provider implements
│   │   └── fake_adapter.py  # offline, deterministic, no network
│   ├── tasks/
│   │   └── parts_extraction.py   # prompt template + pydantic output schema
│   ├── scoring/              # Phase 2
│   ├── runner.py             # loads config + dataset, drives adapters
│   ├── store.py               # Phase 3
│   ├── analysis.py            # Phase 4
│   └── api.py                  # Phase 5
├── dashboard/                  # Phase 5
├── scripts/run_benchmark.py    # CLI entrypoint
└── tests/
```

## Running it (Phase 1)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/run_benchmark.py --config config/config.yaml --dry-run
```

`--dry-run` is required in Phase 1 — it forces every configured model to
use the fake adapter, guaranteeing no network calls regardless of what
`config.yaml` lists. This flag stays useful in later phases too, as a way
to smoke-test a config change without spending API budget.

Run the test suite:

```powershell
pytest
```

## Design decisions worth flagging

- **Adapters are the only seam.** `src/runner.py` talks exclusively to
  `BaseAdapter.generate()`. Adding a real provider in Phase 2 means one
  new adapter file plus one registry entry — no changes to the run loop.
- **The fake adapter is deliberately fallible.** It doesn't reliably
  resist the brand trap and doesn't normalize part numbers — it mimics a
  mediocre real model so Phase 2's scorer has genuine mistakes to catch,
  instead of a rubber-stamp pipeline that always looks correct.
- **Everything config-driven.** Task name, dataset path, model list, and
  run count all come from `config/config.yaml`; nothing behavioral is
  hardcoded in `src/`.
