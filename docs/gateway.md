# Gateway

An OpenAI-compatible proxy (`POST /v1/chat/completions`, `GET /v1/models`). Apps change one URL.

## Modes

| Mode | Who answers | Logged |
|---|---|---|
| `off` | teacher | nothing |
| `observe` | teacher | the call (training data) |
| `shadow` | teacher | the call, plus the student's answer and agreement (background) |
| `serve` | student if confident and valid, else teacher | every call; fallbacks are new training data |

Switch live: `distiller task mode <task> <mode>`, the dashboard, or
`POST /admin/tasks/<task>/mode {"mode": "serve"}`. Modes live in the database. The gateway that
made the change applies it on the next request; other gateways (and changes made with the CLI)
follow within `performance.cache_seconds` (default 1 s), the time modes and API keys are cached
in memory.

Anything that breaks inside Distiller sends the request to the teacher (fail open). If the
teacher itself is unreachable the app gets a 502 in the OpenAI error shape.

## Task identification

1. `X-Distiller-Task` header.
2. `match_system_prompt`: a substring of the system prompt, per task in `distiller.yaml`.
3. Otherwise `unassigned:<hash of the system prompt>`: still logged, and
   [task discovery](automation.md) can turn it into a task.

## Streaming

`stream: true` works in every mode:

- **Student answers** (serve, confident): the answer is computed first, then sent as
  `chat.completion.chunk` events. The confidence must be known before we commit to the student,
  and student answers are short, so this costs nothing noticeable.
- **Teacher answers**: the stream is relayed byte-for-byte and captured at the same time, so the
  call is logged and shadow-compared exactly like a non-streamed one. Audits always use a
  separate non-streaming teacher call.

The official OpenAI SDK is tested against both paths.

## Students: in-process or vLLM

```yaml
tasks:
  banking77:
    mode: serve
    model_dir: best            # runs/banking77/best.json from distiller train
  transactions:
    mode: serve
    model_dir: runs/transactions/models/llm-lora
    serving: {backend: vllm, url: http://gpu-box:8001/v1}
```

`backend: local` (default) loads the model into the gateway: right for encoders, which answer in
milliseconds on CPU. `backend: vllm` keeps only the calibration and threshold in the gateway and
asks a vLLM server, with `logprobs` for confidence and a `json_schema` response format for
extraction tasks. Start one with:

```bash
distiller serve-vllm runs/transactions/models/llm-lora --port 8001
```

An adapter folder is served as a LoRA on its base model; a merged export
(`distiller export ... --out merged/`) is served directly.

## Dashboard

`/dashboard` is the control panel for every task. Per task it shows traffic by route over time,
student coverage, teacher agreement with its Wilson lower bound, p50 latency of student and
teacher, and estimated teacher spend avoided (enter your teacher's prices). Three panels watch
quality: a live calibration plot (stated confidence against how often the teacher agreed), the
confidence histogram with the routing cut-off (drag across it to see how much traffic another
cut-off would keep, and how often the teacher agreed on those), and agreement over time against
the demotion floor. Below that: the latest requests with both answers (click a row for the
detail, filter with text, `route:fallback` or `disagree`, export CSV), mode switching, events,
retrain jobs and discovered tasks. Keys: `j`/`k` switch tasks, `1`-`4` time range, `/` filter,
`t` theme, space pauses the 10 s refresh.

The page itself holds no data; it reads the endpoints below with the admin key (open
`/dashboard?key=dk-...` once, or paste the key when it asks).

## Endpoints

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | app key if required | the proxy |
| `GET /v1/models` | app key if required | passthrough |
| `GET /health` | none | liveness, loaded students |
| `GET /dashboard` | none (shell only) | UI |
| `GET /stats`, `GET /stats/timeseries` | admin | numbers |
| `GET /stats/task/{task}?hours=` | admin | confidence histogram, calibration, cut-off what-if, agreement over time, latency |
| `GET /stats/recent?task=&route=&limit=` | admin | latest calls with inputs and both answers (customer content) |
| `POST /admin/tasks/{task}/mode` | admin | switch mode |
| `POST /admin/tasks/{task}/reload` | admin | reload the student from disk |
| `POST /admin/tasks/{task}/retrain` | admin | queue a retrain |
| `GET /admin/discover` | admin | candidate tasks in untagged traffic |

## Performance

Settings under `performance:` in `distiller.yaml`. The defaults suit most setups.

| Setting | Default | What it does |
|---|---|---|
| `cache_seconds` | 1.0 | How long modes and API keys are cached (0 turns the cache off) |
| `student_batch_size` | 32 | Most requests a student answers in one model pass |
| `student_max_waiting` | 512 | Requests that may wait for a student; beyond this the teacher answers |
| `log_batch_size` | 256 | Most calls written to the database in one transaction |
| `log_max_waiting` | 10000 | Calls that may wait to be logged; beyond this they are answered but not logged |

`teacher.max_connections` (default 1000) limits the requests to the teacher in flight at once.

Calls are logged just after the answer is sent, so a call can take a moment to show up in the
dashboard. On shutdown the gateway waits up to 10 seconds for logging and audits to finish.

One gateway process uses one CPU core for request handling. To use more, run several workers
or machines on one Postgres database ([deployment](deployment.md)).
