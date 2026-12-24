"""Shared Typer apps and argument defaults for every command module."""

import typer

app = typer.Typer(help="Distiller: turn repetitive LLM tasks into small, cheap models.")
data_app = typer.Typer(help="Inspect and prepare task data.")
teacher_app = typer.Typer(help="Use the big model to label inputs or create synthetic data.")
logs_app = typer.Typer(help="Work with traffic logged by the gateway.")
task_app = typer.Typer(help="Change how the gateway handles a task.")
keys_app = typer.Typer(help="Gateway API keys and the log encryption key.")
accounts_app = typer.Typer(help="Hosted tier: customer accounts and pricing terms.")
billing_app = typer.Typer(help="Hosted tier: share-of-savings invoices.")
app.add_typer(data_app, name="data")
app.add_typer(teacher_app, name="teacher")
app.add_typer(logs_app, name="logs")
app.add_typer(task_app, name="task")
app.add_typer(keys_app, name="keys")
app.add_typer(accounts_app, name="accounts")
app.add_typer(billing_app, name="billing")

TASK = typer.Argument(..., help="Path to task.yaml")
CONFIG = typer.Option("distiller.yaml", "--config", "-c", help="Gateway config file")
