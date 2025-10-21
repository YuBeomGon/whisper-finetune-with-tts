"""
[Prefect Flow] Audio processing orchestrator (config-driven wrapper)

This module reads configuration from:
  - dataops/config/settings.py (env + defaults)
  - dataops/config/pipelines/audio_processing.yaml (business params)

It then delegates the heavy lifting to the existing implementation in
dataops.dag.audio_processing_flow to minimize churn, while centralizing
configuration.
"""
from __future__ import annotations
import os
import yaml
from pathlib import Path
from typing import List
from prefect import flow


def _load_yaml_config() -> dict:
    here = Path(__file__).resolve()
    cfg_path = here.parents[3] / "config" / "pipelines" / "audio_processing.yaml"
    # tts-pipe/dataops/config/pipelines/audio_processing.yaml
    if not cfg_path.exists():
        # fallback to repo-root/tts-pipe/dataops/config/pipelines
        cfg_path = here.parents[4] / "tts-pipe" / "dataops" / "config" / "pipelines" / "audio_processing.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _prepare_env_from_settings():
    # Load env via centralized settings loader
    from dataops.config.settings import load_settings
    s = load_settings(validate=True)
    # Expose critical numeric configs to legacy module via env
    os.environ.setdefault("MAX_RETRIES", str(s.MAX_RETRIES))
    os.environ.setdefault("CER_THRESHOLD", str(s.CER_THRESHOLD))
    os.environ.setdefault("OUTPUT_PREFIX", s.OUTPUT_PREFIX)
    os.environ.setdefault("OUTPUT_TZ", s.OUTPUT_TZ)
    os.environ.setdefault("MINIO_BUCKET_TRAIN", s.MINIO_BUCKET_TRAIN)
    os.environ.setdefault("MINIO_BUCKET_NAME", s.MINIO_BUCKET_NAME)
    os.environ.setdefault("WHISPER_MODEL", s.WHISPER_MODEL)


@flow(name="Audio Pipeline (config-driven)")
def audio_pipeline_flow() -> None:
    cfg = _load_yaml_config()
    tables: List[str] = cfg.get("tables", {}).get("source", ["generated_texts"])  # default
    batch_size: int = int(cfg.get("batch_size", 256))
    _prepare_env_from_settings()

    # Import legacy orchestrator AFTER env is prepared so module-level
    # constants read the correct values.
    from dataops.dag.audio_processing_flow import audio_pipeline_orchestrator

    for tbl in tables:
        audio_pipeline_orchestrator(source_table=tbl, batch_size=batch_size, n_runs=999999)


if __name__ == "__main__":
    audio_pipeline_flow()


