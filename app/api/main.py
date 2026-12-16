"""Web API for the digital student twins, and the built frontend for single-command use.

Run from the repository root:  uvicorn app.api.main:app
"""
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[2]
# The twins package lives in src/ and is not installed as a distribution.
sys.path.insert(0, str(ROOT / "src"))

from app.api import schemas  # noqa: E402
from app.api.twin_service import TaskError, TwinService, read_task  # noqa: E402
from twins.skills import STATE_SKILLS  # noqa: E402

MODEL_DIR = ROOT / "models" / "frcsub_v2_transformer"
DATASET_DIR = ROOT / "datasets" / "frcsub_v2"
WEB_DIR = ROOT / "app" / "web" / "dist" / "web" / "browser"

service: TwinService | None = None


@asynccontextmanager
async def lifespan(_app):
    global service
    service = TwinService(MODEL_DIR, DATASET_DIR)
    yield


app = FastAPI(title="Digital student twins", lifespan=lifespan)


def _read(task_text):
    try:
        return read_task(task_text)
    except TaskError as error:
        raise HTTPException(status_code=422, detail=error.code) from None


@app.get("/api/knowledge-space", response_model=schemas.KnowledgeSpace)
def knowledge_space():
    return service.knowledge_space()


@app.post("/api/simulations", response_model=schemas.Simulation)
def simulate(request: schemas.SimulationRequest):
    if request.state_id not in STATE_SKILLS:
        raise HTTPException(status_code=404, detail="unknown_state")
    normalized, task = _read(request.task)
    try:
        answers = service.simulate(request.state_id, task)
    except TaskError as error:
        raise HTTPException(status_code=422, detail=error.code) from None
    return {
        "task": normalized,
        "kind": task.kind,
        "state_id": request.state_id,
        "outside_training_range": service.outside_training_range(task),
        "answers": [asdict(answer) for answer in answers],
    }


@app.post("/api/solving-states", response_model=schemas.SolvingStates)
def solving_states(request: schemas.SolvingStatesRequest):
    normalized, _ = _read(request.task)
    try:
        state_ids = service.solving_states(normalized)
    except TaskError as error:
        raise HTTPException(status_code=422, detail=error.code) from None
    return {"task": normalized, "state_ids": list(state_ids)}


if WEB_DIR.is_dir():
    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        # Angular routes such as /simulacija are not files; they get index.html.
        file = (WEB_DIR / path).resolve()
        if path and file.is_file() and WEB_DIR in file.parents:
            return FileResponse(file)
        if path.startswith("api/"):
            raise HTTPException(status_code=404)
        return FileResponse(WEB_DIR / "index.html")
