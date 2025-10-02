# dataops/scripts/21_generate_contextual_text.py
"""
`documents` 테이블의 공식 스크립트를 바탕으로, 실제 상담 상황에서
사용될 수 있는 다양한 버전의 문장(원문, 의역)을 vLLM으로 생성합니다.
결과는 `contextual_generated_texts` 테이블에 저장됩니다.

- 설정: conf/.env
- 프롬프트: prompts/contextual_text_generation.yaml

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.21_generate_contextual_text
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

# --- ⚙️ 1. 설정 및 초기화 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

VLLM_API_URL = os.getenv("VLLM_API_URL")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")
DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "contextual_text_generation.yaml"
RESPONSE_SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "contextual_text_generation_response.schema.json"

NUM_SAMPLES_TO_GENERATE = 20000 # 총 생성할 샘플 수
BATCH_SIZE = 100 # 배치 저장 단위
TARGET_TABLE_NAME = "contextual_generated_texts"


# --- 헬퍼 함수 ---

def load_documents_from_db(engine):
    """DB에서 document_id와 content를 모두 불러옵니다."""
    print("INFO: DB에서 문서 로딩 중...")
    query = "SELECT document_id, content FROM documents WHERE source_type = 'official_script'"
    df = pd.read_sql(query, engine)
    print(f"INFO: 총 {len(df)}개의 문서를 로드했습니다.")
    return list(df.itertuples(index=False, name=None))

def generate_variants_from_llm(context_chunk: str, model_name: str, api_url: str):
    """주어진 컨텍스트로 vLLM API를 호출하여 여러 버전의 문장을 생성합니다."""
    with open(PROMPT_TEMPLATE_PATH, 'r', encoding='utf-8') as f:
        template_string = f.read()
    final_prompt = template_string.format(context_chunk=context_chunk)
    with open(RESPONSE_SCHEMA_PATH, 'r', encoding='utf-8') as f:
        guided_schema = json.load(f)
    
    payload = {"model": model_name, 
                "messages": [{"role": "user", "content": final_prompt}], 
                "temperature": 0.7, 
                "max_tokens": 1024,
                "guided_json": guided_schema,
                }
    
    try:
        response = requests.post(api_url, json=payload, timeout=180)
        if response.status_code == 200:
            content = response.json()['choices'][0]['message']['content'].strip()
            if "```json" in content:
                content = content.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
            return json.loads(content)
        else:
            print(f"API Error: {response.status_code} - {response.text}")
            return []
    except Exception as e:
        print(f"Exception during API call: {e}")
        return []

def save_batch_to_db(records: list, engine, table_name: str):
    """레코드 목록을 DB에 저장합니다."""
    if not records: return
    df = pd.DataFrame(records)
    try:
        with engine.connect() as connection:
            df.to_sql(table_name, con=connection, if_exists='append', index=False)
        print(f"\n✅ Batch 저장 완료! {len(records)}개 레코드 저장됨.")
    except Exception as e:
        print(f"❌ Batch 저장 중 오류 발생: {e}")


# --- 🚀 2. 메인 실행 로직 ---

def main():
    documents = load_documents_from_db(DB_ENGINE)
    if not documents: return

    # 모든 문서의 내용을 하나의 리스트로 합치고, document_id도 함께 저장
    all_lines_with_id = []
    for doc_id, content in documents:
        lines = content.splitlines()
        for line in lines:
            # 20자 미만인 짧은 줄(메뉴 등)은 제외
            if len(line.strip()) >= 20:
                all_lines_with_id.append((doc_id, line))

    print(f"INFO: 필터링 후 총 {len(all_lines_with_id)}개의 유효한 문장(라인)을 찾았습니다.")
    if len(all_lines_with_id) < 2:
        print("❌ 오류: 컨텍스트를 만들기에 유효한 문장이 부족합니다.")
        return

    print(f"\nINFO: 총 {NUM_SAMPLES_TO_GENERATE}개의 샘플 생성을 시작합니다.")
    
    records_to_insert = []
    for i,_ in tqdm(enumerate(range(NUM_SAMPLES_TO_GENERATE)), desc="Generating contextual sentences"):
        # 1. 랜덤하게 연속된 2개의 문장을 컨텍스트로 선택
        start_index = random.randint(0, len(all_lines_with_id) - 2)
        doc_id1, line1 = all_lines_with_id[start_index]
        doc_id2, line2 = all_lines_with_id[start_index + 1]
        
        # (만약 두 문장이 다른 문서에서 왔다면 건너뛰는 로직도 추가 가능)
        source_doc_id = doc_id1 
        context_chunk = f"{line1}\n{line2}"

        # 2. LLM으로 문장 변형 생성
        generated_variants = generate_variants_from_llm(context_chunk, VLLM_MODEL_NAME, VLLM_API_URL)

        if i % 20 == 0:
            print(f"INFO: {i}번째 문장 생성 완료: {generated_variants}")
        
        # 3. DB에 저장할 레코드 준비
        for variant in generated_variants:
            records_to_insert.append({
                "source_document_id": source_doc_id,
                "source_context": context_chunk,
                "content": variant.get("content"),
                "pron_text": variant.get("pron_text"),
                "generation_type": variant.get("type"),
                "model_name": VLLM_MODEL_NAME,
            })

        # 4. 배치 단위로 DB에 저장
        if len(records_to_insert) >= BATCH_SIZE * 2: # 1번 호출에 3개씩 생성되므로
            save_batch_to_db(records_to_insert, DB_ENGINE, TARGET_TABLE_NAME)
            records_to_insert = []

    # 마지막 남은 데이터 저장
    save_batch_to_db(records_to_insert, DB_ENGINE, TARGET_TABLE_NAME)
    print("\n🎉 모든 문장 생성 및 저장 작업 완료!")

if __name__ == "__main__":
    main()