"""Automated end-to-end verification tests for the FlowSynth AI FastAPI backend."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from simulation.config import PROJECT_ROOT


BASE_URL = "http://127.0.0.1:8001"


def _request(
    path: str,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8")


def run_verification() -> None:
    uvicorn_bin = Path(sys.executable).parent / "uvicorn"
    proc = subprocess.Popen(
        [str(uvicorn_bin), "backend.main:app", "--host", "127.0.0.1", "--port", "8001"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        ready = False
        for _ in range(30):
            try:
                st, _ = _request("/health")
                if st == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        assert ready, "Uvicorn server failed to start within 15s."
        print("PASS: Server started cleanly on", BASE_URL)

        # 1. GET /health
        st, body = _request("/health")
        health = json.loads(body)
        assert st == 200 and health["status"] == "ok" and health["model_available"] is True and health["database_ok"] is True
        print("PASS: GET /health ->", health)

        # 2. GET /scenarios
        st, body = _request("/scenarios")
        scens = [s["name"] for s in json.loads(body)["scenarios"]]
        assert st == 200 and scens == ["normal", "congestion", "incident"]
        print("PASS: GET /scenarios ->", scens)

        # 3. GET /metrics matches actual CSV files on disk
        st, body = _request("/metrics")
        metrics = json.loads(body)
        disk_stat = pd.read_csv(PROJECT_ROOT / "evaluation" / "metrics.csv")
        disk_tstr = pd.read_csv(PROJECT_ROOT / "evaluation" / "tstr_v2_metrics.csv")
        assert st == 200
        assert len(metrics["statistical_metrics"]) == len(disk_stat)
        assert len(metrics["tstr_v2_metrics"]) == len(disk_tstr)
        print("PASS: GET /metrics matches disk CSVs ->", len(disk_stat), "stat rows,", len(disk_tstr), "tstr_v2 rows")

        # 4. POST /generate creates real CSV & persists to SQLite
        st, body = _request("/generate", method="POST", payload={"scenario": "incident", "num_sequences": 3, "seed": 99})
        gen = json.loads(body)
        assert st == 200 and gen["status"] == "completed" and gen["row_count"] == 72
        csv_path = PROJECT_ROOT / gen["output_file"]
        assert csv_path.exists()
        gen_df = pd.read_csv(csv_path)
        assert len(gen_df) == 72 and set(gen_df["scenario"].unique()) == {"incident"}

        conn = sqlite3.connect(str(PROJECT_ROOT / "backend" / "flowsynth.db"))
        row = conn.execute("SELECT job_id, scenario, num_sequences, status, row_count FROM generation_jobs WHERE job_id = ?", (gen["job_id"],)).fetchone()
        conn.close()
        assert row is not None and row[3] == "completed" and row[4] == 72
        print("PASS: POST /generate + SQLite persistence ->", gen["job_id"], gen["output_file"], "rows=", len(gen_df))

        # 5. GET /jobs
        st, body = _request("/jobs")
        jobs = json.loads(body)
        assert st == 200 and any(j["job_id"] == gen["job_id"] for j in jobs)
        print("PASS: GET /jobs ->", len(jobs), "jobs")

        # 6. Validation errors (422)
        for bad_payload in (
            {"scenario": "invalid_mode", "num_sequences": 5},
            {"scenario": "normal", "num_sequences": 0},
            {"scenario": "normal", "num_sequences": 5001},
        ):
            st, _ = _request("/generate", method="POST", payload=bad_payload)
            assert st == 422, f"Expected 422 for {bad_payload}, got {st}"
        print("PASS: Invalid scenario and sequence counts rejected with 422")

        # 7. GET /datasets + download + 404 + path traversal
        st, body = _request("/datasets")
        ds_list = json.loads(body)["datasets"]
        assert st == 200 and any(d["dataset_name"] == gen["dataset_name"] for d in ds_list)
        st, dl_body = _request(f"/datasets/{gen['dataset_name']}/download")
        assert st == 200 and len(dl_body.strip().splitlines()) == 73

        st_404, _ = _request("/datasets/does_not_exist.csv/download")
        assert st_404 == 404

        for trav in ("..%2Fbackend%2Fmain.py", "..%5Cbackend%5Cflowsynth.db", "..%2F..%2Fetc%2Fpasswd"):
            st_t, _ = _request(f"/datasets/{trav}/download")
            assert st_t in (400, 404), f"Unexpected status {st_t} for traversal {trav}"
        print("PASS: GET /datasets, download (200), unknown (404), and path traversal blocked (400/404)")

        # 8. GET /experiments & GET /docs
        st, body = _request("/experiments")
        exp = json.loads(body)
        assert st == 200 and len(exp["checkpoints"]) >= 1 and len(exp["training_experiments"]) >= 1
        st_docs, _ = _request("/docs")
        assert st_docs == 200
        print("PASS: GET /experiments (200) and GET /docs Swagger UI (200)")
        print("ALL_BACKEND_TESTS_PASSED")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    run_verification()
