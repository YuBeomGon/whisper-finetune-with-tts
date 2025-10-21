"""
[Prefect Flow] Text verification (config-driven wrapper)
"""
from __future__ import annotations
import yaml
from pathlib import Path
from prefect import flow


def _load_yaml_config() -> dict:
    here = Path(__file__).resolve()
    cfg_path = here.parents[3] / "config" / "pipelines" / "text_verification.yaml"
    if not cfg_path.exists():
        cfg_path = here.parents[4] / "tts-pipe" / "dataops" / "config" / "pipelines" / "text_verification.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@flow(name="Text Verification (config-driven)")
def text_verification_master_flow():
    cfg = _load_yaml_config()
    tables = cfg.get("tables", ["generated_texts", "contextual_generated_texts"])
    from dataops.dag.text_verification_flow import text_verification_flow as legacy
    for tbl in tables:
        legacy(table_name=tbl)


if __name__ == "__main__":
    text_verification_master_flow()


