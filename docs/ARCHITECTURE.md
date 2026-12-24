# Architecture

Distiller is built engine-first (DECISIONS.md #4). The **training engine** turns a task spec plus examples into a trained, evaluated, calibrated small model. The **gateway** feeds it real traffic and serves its output.

## The full loop

```
             ┌──────────────── distiller.yaml (modes, models) ───────────────┐
customer app ──► gateway ──┬──► teacher (any OpenAI-compatible API)          │
                    │      └──► student (runs/<task>/models/<best>)          │
                    ▼                                                        │
              SQLite logs ── distiller logs export ──► task data (chat JSONL)│
                                                          │                  │
            distiller teacher label / augment ────────────┤                  │
                                                          ▼                  │
                                               distiller train task.yaml     │
                                                          │                  │
                                    report.md + models/<backend>/routing.json┘
```

## Engine flow (`distiller train`)

```
task.yaml + data (+ synthetic, train only)
   │
   ▼
data pipeline ── load ─ validate ─ exact dedup + conflict fix ─ near-dup groups ─ split
   │
   ▼
for each candidate student (encoder, llm-lora):
   train (preset, or a small sweep picked on val)
   predict val + test
   calibrate on val (temperature / isotonic)
   choose confidence threshold on val (Wilson lower bound ≥ target)
   measure coverage + accuracy at that threshold on test
   save model + distiller.json + routing.json
   │
   ▼
report.md + best.json
```

## Gateway request flow (`distiller gateway`)

```
POST /v1/chat/completions
  auth: X-Distiller-Key or Bearer dk-... (required if security.require_api_key / hosted)
  task = header | system-prompt match | unassigned:<hash>
  mode = DB override | distiller.yaml | observe   (cached in memory, performance.cache_seconds)
  off     → teacher
  observe → teacher, log
  shadow  → teacher, log; background: student answers, agreement logged
  serve   → student; confident & valid? → answer (2% audited by teacher in background,
                                           auto-demote to shadow on drift)
                     else → teacher, logged as fallback (new training data)
  stream: student answer sent as chunks; teacher streams relayed and captured for logging
  PII scrubbed (and content encrypted) before storage; drift → shadow + retrain job
  any internal error → teacher (fail open)

  after the answer is sent (gateway/quality.py): log, compare, audit, promote or demote
```

### What keeps it fast

- **The event loop only moves bytes.** Models and databases block, so they run in worker threads.
- **Concurrent work is batched** (`gateway/batching.py`): requests that arrive while the student
  is busy share its next pass; logged calls share a transaction. No timer: an idle student
  answers at once, and a busy one gets bigger batches.
- **Nothing waits for the log.** Calls are written after the answer is sent.
- **Queues are bounded.** If the student falls behind, the teacher answers.
- **Modes and API keys are cached** for `performance.cache_seconds`; a change made through the
  same gateway applies at once.
- **Teacher connections are reused**, up to `teacher.max_connections` (`http_client.py`).
- **vLLM students are asked directly**, all at the same time: vLLM does its own batching.
- **More processes, more throughput:** gateways share nothing but the database, so run several
  workers or machines on one Postgres.

## Code map

| Path | Job |
|---|---|
| `spec.py` | `TaskSpec`: loads and validates `task.yaml` |
| `data/io.py` | Read JSONL/CSV/chat rows into `Example`; `input_from_messages` |
| `data/validate.py` | Check outputs against labels or JSON schema |
| `data/dedup.py` | Exact dedup, label-conflict resolution, MinHash near-dup grouping |
| `data/split.py` | Group-aware, stratified train/val/test split |
| `data/report.py`, `data/pipeline.py` | Data health report; `prepare(spec)` incl. synthetic data |
| `training/base.py` | `Student` interface, save/load, backend registry |
| `training/presets.py` | Default hyperparameters and sweep grids |
| `training/encoder.py` | Encoder + classification head student |
| `training/lora_llm.py` | Small LLM + LoRA student; schema validation, constrained decoding, merge export |
| `eval/metrics.py` | Accuracy/macro-F1, per-field F1, token F1; per-example correctness |
| `eval/calibration.py` | ECE, temperature scaling, isotonic regression |
| `eval/coverage.py` | Coverage-vs-accuracy curve, threshold choice |
| `eval/report.py` | `results.json` + `report.md` |
| `engine.py` | `run(spec)`: the engine flow |
| `teacher.py` | Teacher client: `label`, `augment` |
| `gateway/config.py` | `distiller.yaml` schema, modes |
| `gateway/app.py` | Builds the FastAPI app; its docstring is a reading guide |
| `gateway/routes/` | Endpoints: `openai.py` (`/v1`), `admin.py` (`/admin`), `stats.py` (`/stats`, `/dashboard`) |
| `gateway/auth.py` | Gateway keys, admin checks, hosted-tier accounts, upstream auth |
| `gateway/routing.py` | **The core:** per request, who answers (off / observe / shadow / serve) |
| `gateway/quality.py` | After the answer: logging, shadow comparison, audits, promotion, drift demotion |
| `gateway/state.py` | `Gateway`: config, store, teacher client, loaded students, queues, model reloads |
| `gateway/batching.py` | `Batcher`: concurrent requests → one model pass, one transaction |
| `gateway/cache.py` | `StoreCache`: modes and API keys in memory |
| `gateway/teacher_client.py` | The big model upstream: plain calls and relayed streams |
| `gateway/openai_format.py` | OpenAI response shapes, student SSE, teacher SSE parsing |
| `gateway/identify.py` | Which task a request belongs to |
| `gateway/insights.py` | Per-task dashboard numbers (confidence, calibration, latency) |
| `http_client.py` | Async HTTP client for the teacher and vLLM students |
| `storage/db.py` | `Store`, assembled from one module per topic: `calls.py`, `modes.py`, `metrics.py`, `keys.py`, `jobs.py`, `accounts.py` |
| `storage/base.py`, `connection.py`, `schema.py` | Scrubbing + encryption of stored content; SQLite / Postgres connections; tables and indexes |
| `security/` | API keys (`keys.py`), PII scrubbing (`pii.py`), encryption at rest (`crypto.py`) |
| `serving/registry.py` | A student + calibration + threshold: `LoadedStudent` (in-process), `RemoteStudent` (vLLM) |
| `automation/discover.py` | Find distillable tasks in untagged traffic |
| `automation/retrain.py` | Retrain jobs: original + logged data, publish if promotable |
| `hosted/billing.py` | Share-of-savings invoices per account and month |
| `onboarding.py` | `distiller init` and `distiller doctor` |
| `gateway/static/dashboard.html` | The dashboard (reads `/stats`, `/stats/timeseries`, `/stats/task/<task>`, `/stats/recent`) |
| `cli/` | `distiller ...` commands, one module per group: `engine`, `gateway`, `onboarding`, `keys`, `hosted` (reference: docs/cli.md) |

## Commands

| Command | Does |
|---|---|
| `distiller data check task.yaml` | Data report only (seconds, no GPU) |
| `distiller train task.yaml [--sweep] [--candidates encoder,llm-lora]` | Full engine run |
| `distiller predict <model_dir> "text" ...` | Try a trained student |
| `distiller export <llm model_dir> --out merged/` | Merge LoRA into base weights |
| `distiller teacher label task.yaml --inputs raw.txt --out data.jsonl` | Teacher labels raw inputs |
| `distiller teacher augment task.yaml --out synthetic.jsonl [--per-label N / --total N]` | Synthetic training data |
| `distiller gateway -c distiller.yaml` | Run the gateway |
| `distiller task mode <task> <mode> -c distiller.yaml` | Switch mode live |
| `distiller logs export <task> --out data.jsonl` | Logged traffic → training data |
| `distiller logs stats` | Per-task traffic and agreement |
| `distiller init` / `distiller doctor` | Set up / check a project |
| `distiller keys create/list/revoke` | Gateway API keys |
| `distiller task discover` | Tasks hiding in untagged traffic |
| `distiller retrain <task>` / `retrain-worker` | Queue / run retrains |
| `distiller serve-vllm <model_dir>` | Serve an LLM student with vLLM |
| `distiller accounts ...` / `billing ...` | Hosted tier |
