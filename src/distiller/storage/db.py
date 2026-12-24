"""The Store: one object for everything the gateway keeps.

It is assembled from one small module per topic, so each file reads on its own:

    connection.py  running SQL on SQLite or Postgres from many threads
    schema.py      the tables
    base.py        schema set-up, content scrubbing + encryption
    calls.py       logged calls and training-data export
    modes.py       task modes and the event log
    metrics.py     dashboard, drift and promotion aggregates
    keys.py        gateway API keys
    jobs.py        the retrain queue
    accounts.py    hosted tier: accounts, usage, invoices
"""

from distiller.storage.accounts import AccountsMixin
from distiller.storage.base import StoreBase
from distiller.storage.calls import CallsMixin
from distiller.storage.jobs import JobsMixin
from distiller.storage.keys import KeysMixin
from distiller.storage.metrics import MetricsMixin
from distiller.storage.modes import ModesMixin


class Store(CallsMixin, ModesMixin, MetricsMixin, KeysMixin, JobsMixin, AccountsMixin, StoreBase):
    """Every gateway call, task modes, events, API keys, retrain jobs and accounts."""
