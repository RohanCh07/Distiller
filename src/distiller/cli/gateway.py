"""Run the gateway or a vLLM student server; inspect logs, modes, discovery, retraining."""

import json
from pathlib import Path

import typer

from distiller.cli.common import (
    CONFIG,
    app,
    logs_app,
    task_app,
)

# ---------- gateway ----------


@app.command()
def gateway(
    config: Path = CONFIG,
    host: str = "127.0.0.1",
    port: int = 8000,
    workers: int = typer.Option(1, help="Worker processes (each loads its own students)"),
) -> None:
    """Run the OpenAI-compatible gateway. Point OPENAI_BASE_URL at http://host:port/v1.

    Several workers (or several machines) can share one database: task modes, keys and
    drift demotion live there. Use Postgres when the gateways are on different machines.
    """
    import logging
    import os

    import uvicorn

    from distiller.gateway.app import create_app
    from distiller.gateway.config import GatewayConfig

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # not a line per teacher call
    cfg = GatewayConfig.load(config)  # validate before forking workers
    if workers > 1:
        os.environ["DISTILLER_CONFIG"] = str(config.resolve())
        uvicorn.run(
            "distiller.gateway.app:app_from_env",
            factory=True,
            host=host,
            port=port,
            workers=workers,
        )
    else:
        uvicorn.run(create_app(cfg), host=host, port=port)


@app.command("serve-vllm")
def serve_vllm(
    model_dir: Path = typer.Argument(..., help="runs/<task>/models/llm-lora, or a merged export"),
    port: int = typer.Option(8001),
    print_only: bool = typer.Option(False, "--print", help="Print the command, do not run it"),
    extra: list[str] = typer.Argument(None, help="Extra vLLM flags after --"),
) -> None:
    """Serve an LLM student with vLLM (GPU). Then set the task's serving.backend: vllm.

    An adapter folder is served as a LoRA on its base model; a merged export (from
    `distiller export`) is served directly.
    """
    import os
    import shlex

    meta = json.loads((model_dir / "distiller.json").read_text())
    if meta["backend"] != "llm-lora":
        raise typer.BadParameter("only llm-lora students can be served by vLLM")
    name = meta["spec"]["name"]
    if (model_dir / "adapter_config.json").exists():
        cmd = [
            "vllm", "serve", meta["hparams"]["model"],
            "--enable-lora", "--lora-modules", f"{name}={model_dir.resolve()}",
            "--max-lora-rank", str(meta["hparams"].get("lora_r", 16)),
        ]  # fmt: skip
    else:
        cmd = ["vllm", "serve", str(model_dir.resolve()), "--served-model-name", name]
    cmd += ["--port", str(port), *(extra or [])]
    print(shlex.join(cmd))
    print(f"Gateway config:  tasks.{name}.serving: {{backend: vllm, url: http://<host>:{port}/v1}}")
    if not print_only:
        os.execvp(cmd[0], cmd)


@logs_app.command("export")
def logs_export(
    task: str = typer.Argument(..., help="Task name"),
    out: Path = typer.Option(..., help="JSONL to write (chat format)"),
    config: Path = CONFIG,
) -> None:
    """Turn logged teacher answers into a training file for `distiller train`."""
    from distiller.gateway.config import GatewayConfig

    store = GatewayConfig.load(config).open_store()
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for row in store.export_training_rows(task):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"Exported {n} examples for {task} -> {out}")


@logs_app.command("stats")
def logs_stats(config: Path = CONFIG) -> None:
    """Per-task traffic, routing and agreement."""
    from distiller.gateway.config import GatewayConfig

    store = GatewayConfig.load(config).open_store()
    print(json.dumps({"tasks": store.stats(), "events": store.events()}, indent=2, default=str))


@task_app.command("mode")
def task_mode(
    task: str = typer.Argument(...),
    mode: str = typer.Argument(..., help="off | observe | shadow | serve"),
    config: Path = CONFIG,
) -> None:
    """Switch a task's mode (takes effect on the next request; no restart)."""
    from distiller.gateway.config import GatewayConfig, Mode

    GatewayConfig.load(config).open_store().set_mode(task, Mode(mode).value, reason="cli")
    print(f"{task} -> {mode}")


@task_app.command("discover")
def task_discover(
    config: Path = CONFIG,
    min_calls: int = typer.Option(100, help="Ignore prompt groups with fewer logged answers"),
    write: Path = typer.Option(None, help="Write <dir>/<name>/task.yaml + data.jsonl per proposal"),
    adopt: bool = typer.Option(False, help="Also move the group's logged calls to the new name"),
) -> None:
    """Find repeated untagged prompts that could become tasks."""
    from distiller.automation import discover as disc
    from distiller.gateway.config import GatewayConfig

    cfg = GatewayConfig.load(config)
    store = cfg.open_store()
    found = disc.discover(store, min_calls=min_calls, taken=set(cfg.tasks))
    if not found:
        print(f"No untagged prompt group has {min_calls}+ logged teacher answers yet.")
        return
    for c in found:
        mark = "proposed" if c.proposed else "skipped"
        print(f"{c.group}  {c.calls} calls  -> {mark}: {c.type or '-'} ({c.reason})")
        print(f"    name: {c.name}   prompt: {c.system_prompt[:70]!r}")
        if c.labels:
            print(
                f"    labels ({len(c.labels)}): {', '.join(c.labels[:8])}{' ...' if len(c.labels) > 8 else ''}"
            )
        if not c.proposed:
            continue
        if write:
            path = disc.write_candidate(store, c, write)
            print(f"    wrote {path}")
        if adopt:
            print(f"    moved {disc.adopt(store, c)} calls to task {c.name}")
            print(
                f"    add to distiller.yaml:  tasks: {{{c.name}: "
                f"{{mode: observe, match_system_prompt: {c.match_system_prompt!r}}}}}"
            )


@app.command()
def retrain(task: str = typer.Argument(...), config: Path = CONFIG) -> None:
    """Queue a retrain of a task on its original data plus logged traffic."""
    from distiller.gateway.config import GatewayConfig

    job = GatewayConfig.load(config).open_store().enqueue_retrain(task, "cli")
    print(f"Queued job {job}" if job else f"A retrain for {task} is already queued or running")


@app.command("retrain-worker")
def retrain_worker(
    config: Path = CONFIG,
    once: bool = typer.Option(False, help="Run at most one job, then exit"),
    poll: float = typer.Option(30, help="Seconds between queue checks"),
) -> None:
    """Run queued retrain jobs (on a machine that can train; a GPU for LLM students)."""
    from distiller.automation.retrain import work_once, worker_loop
    from distiller.gateway.config import GatewayConfig

    cfg = GatewayConfig.load(config)
    store = cfg.open_store()
    if once:
        job = work_once(cfg, store)
        print("No queued jobs" if job is None else f"{job['status']}: {job['detail']}")
    else:
        worker_loop(cfg, store, poll_seconds=poll)
