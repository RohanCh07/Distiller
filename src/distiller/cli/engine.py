"""Train, evaluate, predict, export, and use the teacher to label or augment data."""

import json
from pathlib import Path

import typer

from distiller import __version__
from distiller.cli.common import (
    TASK,
    app,
    data_app,
    teacher_app,
)


@app.command()
def version() -> None:
    print(__version__)


# ---------- engine ----------


@data_app.command("check")
def data_check(task: Path = TASK) -> None:
    """Validate, dedup and split the data; write a data health report."""
    from distiller.data.pipeline import data_dir, prepare
    from distiller.spec import TaskSpec

    spec = TaskSpec.load(task)
    prepared = prepare(spec)
    print(prepared.report.to_markdown())
    print(f"Written to {data_dir(spec)}")


@app.command()
def train(
    task: Path = TASK,
    candidates: str = typer.Option(
        None, help="Comma-separated backends, e.g. encoder,llm-lora (default: by task type)"
    ),
    sweep: bool = typer.Option(None, "--sweep/--no-sweep", help="Try a small hyperparameter grid"),
) -> None:
    """Prepare data, train and compare students, calibrate, and write report.md."""
    from distiller.engine import run
    from distiller.spec import TaskSpec

    spec = TaskSpec.load(task)
    names = [c.strip() for c in candidates.split(",")] if candidates else None
    result = run(spec, names, sweep=sweep)
    print(result.report_path.read_text(encoding="utf-8"))


@app.command()
def predict(
    model_dir: Path = typer.Argument(..., help="runs/<task>/models/<backend>"),
    text: list[str] = typer.Argument(..., help="One or more inputs"),
) -> None:
    """Run a trained student on some inputs (shows calibrated confidence and route)."""
    from distiller.data.io import serialize_output
    from distiller.serving.registry import LoadedStudent

    student = LoadedStudent(model_dir)
    for t, ans in zip(text, student.answer(text)):
        route = "student" if ans.confident else "teacher (low confidence)"
        print(
            f"{t!r}\n  -> {serialize_output(ans.output)}  conf={ans.confidence:.3f}  route={route}"
        )


@app.command()
def export(
    model_dir: Path = typer.Argument(..., help="runs/<task>/models/llm-lora"),
    out: Path = typer.Option(..., help="Folder for the merged model"),
) -> None:
    """Merge a LoRA adapter into its base model (for vLLM, or GGUF conversion via llama.cpp)."""
    import shutil

    from distiller.training.base import Student

    student = Student.load(model_dir)
    if not hasattr(student, "export_merged"):
        raise typer.BadParameter("only llm-lora students have an adapter to merge")
    student.export_merged(out)
    shutil.copy(model_dir / "routing.json", out / "routing.json")
    print(f"Merged model written to {out}")


# ---------- teacher ----------


@teacher_app.command("label")
def teacher_label(
    task: Path = TASK,
    inputs: Path = typer.Option(..., help="Text file, one input per line"),
    out: Path = typer.Option(..., help="JSONL to write (input/output rows)"),
    model: str = typer.Option(None, help="Teacher model (or DISTILLER_TEACHER_MODEL)"),
) -> None:
    """Get teacher outputs for raw inputs."""
    from distiller.spec import TaskSpec
    from distiller.teacher import Teacher, TeacherConfig

    spec = TaskSpec.load(task)
    texts = [ln.strip() for ln in inputs.read_text(encoding="utf-8").splitlines() if ln.strip()]
    outputs = Teacher(TeacherConfig.from_env(model)).label(spec, texts)
    kept = 0
    with out.open("w", encoding="utf-8") as f:
        for t, o in zip(texts, outputs):
            if o is not None:
                f.write(json.dumps({"input": t, "output": o}, ensure_ascii=False) + "\n")
                kept += 1
    print(f"Labelled {kept}/{len(texts)} inputs -> {out} ({len(texts) - kept} failed validation)")


@teacher_app.command("augment")
def teacher_augment(
    task: Path = TASK,
    out: Path = typer.Option(..., help="JSONL to append synthetic rows to"),
    per_label: int = typer.Option(None, help="Classification: top every label up to this many"),
    total: int = typer.Option(None, help="Extraction/generation: how many new examples"),
    model: str = typer.Option(None, help="Teacher model (or DISTILLER_TEACHER_MODEL)"),
) -> None:
    """Create new teacher-labelled examples (training only; never used for val/test)."""
    from distiller.data.io import load_examples
    from distiller.spec import TaskSpec
    from distiller.teacher import Teacher, TeacherConfig, to_row

    spec = TaskSpec.load(task)
    real = load_examples(spec).examples
    new = Teacher(TeacherConfig.from_env(model)).augment(spec, real, per_label, total)
    with out.open("a", encoding="utf-8") as f:
        for ex in new:
            f.write(to_row(ex) + "\n")
    print(f"Added {len(new)} synthetic examples to {out}")
    if spec.data.synthetic_path is None or spec.data.synthetic_path.resolve() != out.resolve():
        print("Set data.synthetic_path in task.yaml to this file to use them.")
