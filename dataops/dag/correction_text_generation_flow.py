# dataops/dag/correction_text_generation_flow.py
"""
[Prefect Flow] 오류 교정 기반 텍스트 생성 파이프라인 (구현 로직)

stt_error_dictionary의 데이터를 바탕으로, LLM을 이용해 완벽하게 교정된
문장과 발음용 텍스트를 생성하고 `corrected_generated_texts` 테이블에 저장합니다.
"""
import os
import json
import yaml
import random
import requests
import pandas as pd
from sqlalchemy import create_engine
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from prefect import task, flow
from prefect.cache_policies import NO_CACHE
from typing import List, Dict, Any

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)
VLLM_API_URL = os.getenv("VLLM_API_URL")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")
DATABASE_URL = os.getenv("DATABASE_URL")
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "transcript_correction.yaml"
# '오류 교정' 프롬프트는 '창의적+발음' 텍스트를 생성하므로, 기존 스키마 재사용
RESPONSE_SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "text_generation_response.schema.json"

TARGET_TABLE_NAME = "corrected_generated_texts"

# --- 헬퍼 함수 ---
def save_batch_to_db(records: list, engine, table_name: str):
    if not records: return
    df = pd.DataFrame(records)
    try:
        with engine.connect() as connection:
            with connection.begin():
                df.to_sql(table_name, con=connection, if_exists='append', index=False)
        print(f"\n✅ Batch 저장 완료! {len(records)}개 레코드 저장됨.")
    except Exception as e:
        print(f"❌ Batch 저장 중 오류 발생: {e}")

# --- 💧 Tasks ---

@task(name="Load Error Dictionary Data", cache_policy=NO_CACHE)
def load_error_data_task(db_url: str) -> List[Dict[str, Any]]:
    """DB의 stt_error_dictionary에서 (오류, 교정, 문장) 세트를 불러옵니다."""
    print("INFO: DB에서 오류 교정 데이터 로딩 중...")
    engine = create_engine(db_url)
    # context_sentences 배열을 풀어서(unnest) 각 문장을 별도의 row로 만듭니다.
    query = """
        SELECT error_id, misrecognized_term, corrected_term, unnest(context_sentences) as sentence
        FROM stt_error_types;
    """
    df = pd.read_sql(query, engine)
    return df.to_dict('records')

@task(name="Generate Corrected Text Batch", retries=2, retry_delay_seconds=10)
def generate_corrected_text_task(error_data: List[Dict[str, Any]], cfg: dict):
    num_to_generate = cfg.get('num_samples', 200)
    print(f"INFO: 총 {num_to_generate}개의 교정 문장 생성을 시작합니다.")
    
    with open(PROMPT_TEMPLATE_PATH, 'r', encoding='utf-8') as f:
        template_string = f.read()
        
    with open(RESPONSE_SCHEMA_PATH, 'r', encoding='utf-8') as f:
        guided_schema = json.load(f)

    if not error_data:
        raise ValueError("교정할 원본 데이터가 없습니다. 'stt_error_types'를 먼저 채워주세요.")

    db_engine = create_engine(DATABASE_URL)
    records_to_insert = []
    for _ in tqdm(range(num_to_generate), desc="Generating corrected sentences"):
        # 전체 오류 목록에서 랜덤으로 하나를 샘플링
        source_record = random.choice(error_data)

        final_prompt = template_string.format(
            corrected_term=source_record['corrected_term'],
            misrecognized_term=source_record['misrecognized_term'],
            context_sentence=source_record['sentence'] # array
        )
        
        payload = {
            "model": VLLM_MODEL_NAME, 
            "messages": [{"role": "user", "content": final_prompt}], 
            "temperature": cfg.get('temperature', 0.8), 
            "max_tokens": cfg.get('max_tokens', 1024),
            "guided_json": guided_schema
        }
        
        try:
            response = requests.post(VLLM_API_URL, json=payload, timeout=180)
            if response.status_code == 200:
                # Guided Decoding을 사용하면 응답이 이미 JSON 문자열이므로 바로 파싱
                generated_json = json.loads(response.json()['choices'][0]['message']['content'].strip())
                
                records_to_insert.append({
                    "source_error_id": source_record['error_id'],
                    "source_sentence": source_record['sentence'],
                    "content": generated_json.get("creative_text"),
                    "pron_text": generated_json.get("pronunciation_text"),
                    "model_name": VLLM_MODEL_NAME,
                })
        except Exception as e:
            print(f"WARN: API 호출/파싱 에러. 건너뜁니다. 에러: {e}")

        if len(records_to_insert) >= cfg.get('batch_size', 100):
            save_batch_to_db(records_to_insert, db_engine, TARGET_TABLE_NAME)
            records_to_insert = []

    if records_to_insert:
        save_batch_to_db(records_to_insert, db_engine, TARGET_TABLE_NAME)

# --- 🌊 Flow ---
@flow(name="Correction-Based Text Generation")
def correction_text_generation_flow(cfg: dict):
    print("🚀 Flow 시작: 오류 교정 기반 텍스트 생성")
    error_data = load_error_data_task(DATABASE_URL)
    generate_corrected_text_task(error_data, cfg)
    print("🏁 Flow 종료.")

if __name__ == "__main__":
    # 이 파일이 직접 실행될 때를 위한 예시 (num_samples는 래퍼에서 전달받는 것이 원칙)
    correction_text_generation_flow()