"""Operator actions: change a task's mode, reload its model, queue a retrain, discover tasks."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from distiller.gateway.auth import require_admin
from distiller.gateway.config import Mode
from distiller.gateway.state import Gateway


class ModeUpdate(BaseModel):
    mode: Mode


def router(gw: Gateway) -> APIRouter:
    r = APIRouter(prefix="/admin")

    @r.post("/tasks/{task}/mode")
    def set_mode(task: str, payload: ModeUpdate, request: Request):
        require_admin(gw, request, platform=True)
        gw.store.set_mode(task, payload.mode.value, reason="admin api")
        return {"task": task, "mode": payload.mode.value}

    @r.post("/tasks/{task}/reload")
    def reload_task(task: str, request: Request):
        require_admin(gw, request, platform=True)
        if task not in gw.config.tasks:
            raise HTTPException(404, detail={"error": {"message": f"unknown task {task}"}})
        loaded = gw.load_student(task, force=True)
        return {"task": task, "reloaded": loaded, "model_dir": gw.loaded_from.get(task)}

    @r.post("/tasks/{task}/retrain")
    def queue_retrain(task: str, request: Request):
        require_admin(gw, request, platform=True)
        job = gw.store.enqueue_retrain(task, "admin api")
        return {"task": task, "queued": job is not None, "job_id": job}

    @r.get("/discover")
    def discover_tasks(request: Request, min_calls: int = 50):
        from distiller.automation.discover import discover

        require_admin(gw, request, platform=True)
        found = discover(gw.store, min_calls=min_calls, taken=set(gw.config.tasks))
        fields = ("group", "calls", "type", "reason", "name", "labels", "output_schema", "samples")
        return {"candidates": [{f: getattr(c, f) for f in fields} for c in found]}

    return r
