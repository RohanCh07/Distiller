"""The `distiller` command line. One module per command group; `app` is the entry point.

engine.py      data check, train, predict, export, teacher label / augment
gateway.py     gateway, serve-vllm, logs, task mode / discover, retrain
onboarding.py  init, doctor
keys.py        API keys and the encryption key
hosted.py      accounts and billing
"""

from importlib import import_module

from distiller.cli.common import app

# Importing a module registers its commands; this order is the order in --help.
for _module in ("engine", "gateway", "onboarding", "keys", "hosted"):
    import_module(f"distiller.cli.{_module}")

__all__ = ["app"]
