# dataops/flows/text/contextual_text_generation_flow.py
"""
[Prefect Flow] Contextual text generation (config-driven wrapper)
"""
from __future__ import annotations
import yaml
from pathlib import Path
from prefect import flow


def _load_yaml_config() -> dict:
    here = Path(__file__).resolve()
    cfg_path = here.parents[2] / "config" / "pipelines" / "text_generation" / "contextual.yaml"
    if not cfg_path.exists():
        cfg_path = here.parents[5] / "tts-pipe" / "dataops" / "config" / "pipelines" / "text_generation" / "contextual.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@flow(name="Contextual Text Generation (config-driven)")
def contextual_text_generation_flow():
    cfg = _load_yaml_config()
    from dataops.dag.contextual_text_generation_flow import contextual_text_generation_flow as legacy
    legacy(cfg)


if __name__ == "__main__":
    contextual_text_generation_flow()


