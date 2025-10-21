# dataops/flows/text/correction_text_generation_flow.py
"""
[Prefect Flow] Correction-based text generation (config-driven wrapper)
"""
import yaml
from pathlib import Path
from prefect import flow

# --- 설정 로드 함수 ---
def _load_yaml_config() -> dict:
    here = Path(__file__).resolve()
    # /dataops/flows/text/ -> /dataops/flows/ -> /dataops/ -> /
    cfg_path = here.parents[2] / "config" / "pipelines" / "text_generation" / "correction.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

# --- 다른 폴더(dag)에 있는 실제 Flow 구현을 import ---
from dataops.dag.correction_text_generation_flow import correction_text_generation_flow as correction_impl_flow

# --- 래퍼 Flow ---
@flow(name="Correction-Based Text Generation (config-driven)")
def correction_text_generation_flow():
    """설정 파일을 읽어 실제 텍스트 생성 Flow를 실행합니다."""
    print("▶️ Wrapper Flow 시작: 설정을 로드하고 구현부를 호출합니다.")
    cfg = _load_yaml_config()
    # 설정(cfg)에서 num_samples 값을 가져와 실제 로직 호출
    correction_impl_flow(cfg)
    print("◀️ Wrapper Flow 종료.")

if __name__ == "__main__":
    correction_text_generation_flow()