# dataops/dag/text_pipeline_flow.py
"""
[Prefect Master Flow] 텍스트 생성 및 검증 전체 파이프라인

1. 키워드 기반 텍스트 생성 (`generated_texts` 테이블 채우기)
2. 문맥 기반 텍스트 생성 (`contextual_generated_texts` 테이블 채우기)
3. 생성된 모든 텍스트 검증 (각 테이블의 `verification_status` 업데이트)

사용법:
python -m dataops.dag.text_pipeline_flow
"""
from prefect import flow, task
from pathlib import Path
from dotenv import load_dotenv

# --- ⚙️ 설정 ---
# .env 파일은 각 subflow 내부에서 로드되므로 여기서는 로드할 필요 없음

# --- 💧 다른 DAG 파일에서 @flow 함수들을 import ---
# 각 파일의 @flow 함수를 가져와 subflow로 사용합니다.
from .keyword_text_generation_flow import keyword_text_generation_flow
from .contextual_text_generation_flow import contextual_text_generation_flow
from .text_verification_flow import text_verification_flow

# --- 🌊 Master Flow ---

@flow(name="Full Text Generation and Verification Pipeline")
def text_pipeline_flow(
    num_keyword_samples: int = 10000,
    num_contextual_samples: int = 5000
):
    """
    텍스트 생성부터 검증까지의 모든 단계를 순차적으로 실행합니다.
    이 Flow를 실행하기 전에 vLLM 서버가 켜져 있어야 합니다.
    """
    print("🚀 MASTER FLOW: 전체 텍스트 파이프라인 시작")

    # --- 1단계: 2종류의 텍스트 생성 Flow 실행 ---
    print("\n[단계 1/2] 텍스트 생성 Flow들을 시작합니다...")
    # .wait()를 호출하여 해당 subflow가 끝날 때까지 기다립니다.
    
    # make defalut cfg for test
    cfg = {
        "num_samples": 100,
        "batch_size": 100,
        "temperature": 0.8,
        "max_tokens": 1024
    }
    
    keyword_text_generation_flow(cfg)
    contextual_text_generation_flow(cfg)
    correction_text_generation_flow(cfg)
    print("✅ 모든 텍스트 생성 완료.")

    # --- 2단계: 텍스트 검증 Flow 실행 ---
    print("\n[단계 2/2] 텍스트 검증 Flow들을 시작합니다...")
    # 키워드 기반 생성 텍스트 검증
    text_verification_flow(table_name="generated_texts")
    text_verification_flow(table_name="contextual_generated_texts")
    text_verification_flow(table_name="corrected_generated_texts")
    print("✅ 모든 텍스트 검증 완료.")
    
    print("\n🏁 MASTER FLOW: 전체 텍스트 파이프라인 성공적으로 종료")

if __name__ == "__main__":
    text_pipeline_flow(
        num_keyword_samples=3000, 
        num_contextual_samples=1000
    )