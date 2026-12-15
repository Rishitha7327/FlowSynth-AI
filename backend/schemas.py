"""Pydantic schemas for FlowSynth AI FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


ScenarioName = Literal["normal", "congestion", "incident"]


class HealthResponse(BaseModel):
    status: str
    checkpoint_path: str
    model_available: bool
    database_path: str
    database_ok: bool


class ScenarioInfo(BaseModel):
    name: str
    seed: int
    description: str
    sumocfg_path: str
    output_filename: str
    has_incident: bool


class ScenariosResponse(BaseModel):
    scenarios: List[ScenarioInfo]


class MetricsResponse(BaseModel):
    statistical_metrics: List[Dict[str, Any]]
    tstr_v2_metrics: List[Dict[str, Any]]
    statistical_source: str
    tstr_v2_source: str


class GenerateRequest(BaseModel):
    scenario: ScenarioName
    num_sequences: int = Field(default=50, ge=1, le=5000)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class GenerationJobResponse(BaseModel):
    job_id: str
    scenario: str
    num_sequences: int
    status: str
    created_at: str
    output_file: Optional[str] = None
    dataset_name: Optional[str] = None
    row_count: Optional[int] = None
    error_message: Optional[str] = None


class DatasetInfo(BaseModel):
    dataset_name: str
    category: str
    relative_path: str
    size_bytes: int
    row_count: int


class DatasetsResponse(BaseModel):
    datasets: List[DatasetInfo]


class ExperimentsResponse(BaseModel):
    checkpoints: List[Dict[str, Any]]
    training_experiments: List[Dict[str, Any]]
    evaluation_reports: List[Dict[str, Any]]
