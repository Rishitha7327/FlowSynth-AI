"""FastAPI application for FlowSynth AI."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.database import JobRepository
from backend.schemas import (
    DatasetsResponse,
    ExperimentsResponse,
    GenerateRequest,
    GenerationJobResponse,
    HealthResponse,
    MetricsResponse,
    ScenariosResponse,
)
from backend.services import (
    DEFAULT_CHECKPOINT_PATH,
    discover_datasets,
    get_scenarios_metadata,
    list_experiments,
    load_evaluation_metrics,
    resolve_dataset_path,
    run_generation_job,
)
from simulation.config import PROJECT_ROOT


DB_PATH = PROJECT_ROOT / "backend" / "flowsynth.db"
job_repo = JobRepository(DB_PATH)

app = FastAPI(
    title="FlowSynth AI API",
    description="Synthetic traffic data generation and evaluation API powered by SUMO + Conditional TimeGAN.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    """Return API status, TimeGAN checkpoint availability, and SQLite health."""
    db_ok = job_repo.ping()
    return HealthResponse(
        status="ok",
        checkpoint_path=str(DEFAULT_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        model_available=DEFAULT_CHECKPOINT_PATH.exists(),
        database_path=str(DB_PATH.relative_to(PROJECT_ROOT)),
        database_ok=db_ok,
    )


@app.get("/scenarios", response_model=ScenariosResponse, tags=["Simulation"])
def get_scenarios() -> ScenariosResponse:
    """Return available traffic scenarios (normal, congestion, incident)."""
    return ScenariosResponse(scenarios=get_scenarios_metadata())


@app.get("/metrics", response_model=MetricsResponse, tags=["Evaluation"])
def get_metrics() -> MetricsResponse:
    """Return statistical fidelity metrics and TSTR v2 downstream utility metrics."""
    try:
        return MetricsResponse(**load_evaluation_metrics())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/generate", response_model=GenerationJobResponse, tags=["Generation"])
def post_generate(payload: GenerateRequest) -> GenerationJobResponse:
    """Generate synthetic traffic sequences using timegan_full_v1.pt and log job to SQLite."""
    try:
        job = run_generation_job(
            repo=job_repo,
            scenario=payload.scenario,
            num_sequences=payload.num_sequences,
            seed=payload.seed,
        )
        return GenerationJobResponse(**job)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc


@app.get("/jobs", response_model=list[GenerationJobResponse], tags=["Generation"])
def get_jobs(limit: int = 50) -> list[GenerationJobResponse]:
    """List recent synthetic generation jobs stored in SQLite."""
    return [GenerationJobResponse(**row) for row in job_repo.list_jobs(limit=limit)]


@app.get("/datasets", response_model=DatasetsResponse, tags=["Datasets"])
def get_datasets() -> DatasetsResponse:
    """List available real and synthetic CSV datasets."""
    items, _ = discover_datasets()
    return DatasetsResponse(datasets=items)


@app.get("/datasets/{dataset_name}/download", tags=["Datasets"])
def download_dataset(dataset_name: str) -> FileResponse:
    """Download a registered CSV dataset safely."""
    try:
        path = resolve_dataset_path(dataset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return FileResponse(
        path=str(path),
        media_type="text/csv",
        filename=path.name,
    )


@app.get("/experiments", response_model=ExperimentsResponse, tags=["Experiments"])
def get_experiments() -> ExperimentsResponse:
    """Return available checkpoints, training histories, and evaluation reports."""
    return ExperimentsResponse(**list_experiments())
