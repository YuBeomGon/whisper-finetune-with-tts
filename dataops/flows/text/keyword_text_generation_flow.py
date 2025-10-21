"""
[Prefect Flow] Keyword-based text generation (config-driven wrapper)
Delegates to existing implementation, centralizing configuration.
"""
from __future__ import annotations
import yaml
from pathlib import Path
from prefect import flow


def _load_yaml_config() -> dict:
    here = Path(__file__).resolve()
    cfg_path = here.parents[2] / "config" / "pipelines" / "text_generation" / "keyword.yaml"
    if not cfg_path.exists():
        cfg_path = here.parents[5] / "tts-pipe" / "dataops" / "config" / "pipelines" / "text_generation" / "keyword.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@flow(name="Keyword Text Generation (config-driven)")
def keyword_text_generation_flow():
    cfg = _load_yaml_config()
    from dataops.dag.keyword_text_generation_flow import keyword_text_generation_flow as legacy
    legacy(cfg)


if __name__ == "__main__":
    keyword_text_generation_flow()


