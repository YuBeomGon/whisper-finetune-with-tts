# dataops/dag/text_verification_flow.py
"""
[Prefect Flow] 생성된 텍스트 검증 파이프라인
지정된 테이블의 'unverified' 텍스트를 LLM으로 검증하고 상태를 업데이트합니다.
"""
import os, json, yaml, requests, pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
from dotenv import load_dotenv
from prefect import task, flow
from prefect.cache_policies import NO_CACHE
from typing import List, Dict, Any

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)
VLLM_API_URL = os.getenv("VLLM_API_URL")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")
DATABASE_URL = os.getenv("DATABASE_URL")
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "text_verification.yaml"

# --- 💧 Tasks ---

@task(name="Load Prompt Template")
def load_prompt_template_task(path: Path) -> str:
    """YAML 프롬프트 파일을 통째로 문자열 템플릿으로 읽어옵니다."""
    print(f"INFO: 프롬프트 템플릿 로딩 중... ({path})")
    with open(path, 'r', encoding='utf--8') as f:
        return f.read()

@task(name="Fetch Unverified Texts", cache_policy=NO_CACHE)
def fetch_unverified_texts_task(db_url: str, table_name: str, batch_size: int = 200) -> List[Dict[str, Any]]:
    print(f"INFO: `{table_name}` 테이블에서 검증 대기 텍스트 로딩 중...")
    engine = create_engine(db_url)
    pk_column = "generated_id"
    query = f"SELECT {pk_column} as id, content, pron_text FROM {table_name} WHERE verification_status = 'unverified' LIMIT {batch_size}"
    df = pd.read_sql(query, engine)
    return df.to_dict('records')

@task(name="Verify One Text with LLM", retries=3, retry_delay_seconds=15)
def verify_one_text_task(record: Dict[str, Any], template_string: str) -> Dict[str, Any]:
    """하나의 텍스트 쌍을 검증 프롬프트로 LLM에 요청합니다."""
    final_prompt = template_string.format(creative_text=record['content'], pron_text=record['pron_text'])
    
    payload = {"model": VLLM_MODEL_NAME, "messages": [{"role": "user", "content": final_prompt}], "temperature": 0.0, "max_tokens": 5}
    
    try:
        response = requests.post(VLLM_API_URL, json=payload, timeout=60)
        if response.status_code == 200:
            result = response.json()['choices'][0]['message']['content'].strip().upper()
            status = 'approved' if "APPROVED" in result else 'rejected'
            return {'id': record['id'], 'status': status}
        return {'id': record['id'], 'status': 'rejected'}
    except Exception as e:
        print(f"Exception during verification for ID {record['id']}: {e}")
        return {'id': record['id'], 'status': 'rejected'}

@task(name="Update Verification Status in DB", cache_policy=NO_CACHE)
def update_db_status_task(results: List[Dict[str, Any]], db_url: str, table_name: str):
    if not results:
        print("INFO: 업데이트할 검증 결과가 없습니다.")
        return
        
    engine = create_engine(db_url)
    pk_column = "generated_id"
    
    update_params = [{'new_status': r['status'], 'record_id': r['id']} for r in results if r]
    if not update_params: return

    update_stmt = text(f"UPDATE {table_name} SET verification_status = :new_status WHERE {pk_column} = :record_id")
    
    try:
        with engine.connect() as connection:
            with connection.begin():
                connection.execute(update_stmt, update_params)
        print(f"✅ `{table_name}` 테이블에 {len(results)}개 상태 업데이트 완료!")
    except Exception as e:
        print(f"❌ DB 업데이트 중 오류 발생: {e}")

# --- 🌊 Flow ---
@flow(name="Text Verification Pipeline")
def text_verification_flow(table_name: str):
    print(f"🚀 Flow 시작: `{table_name}` 테이블의 모든 'unverified' 데이터 검증")
    
    # 프롬프트 템플릿을 딱 한 번만 로드
    prompt_template_string = load_prompt_template_task(PROMPT_TEMPLATE_PATH) # load_prompt_template_task 정의 필요
    
    # --- ▼▼▼ [수정된 부분] while 루프 추가 ▼▼▼ ---
    loop_count = 0
    while True:
        loop_count += 1
        print(f"\nINFO: Verifying batch #{loop_count}...")
        
        # 1. 검증할 텍스트 '한 배치'를 가져옵니다.
        unverified_texts = fetch_unverified_texts_task(
            db_url=DATABASE_URL, 
            table_name=table_name, 
            batch_size=200
        )
        
        # 2. 만약 가져올 텍스트가 더 이상 없다면, 루프를 종료합니다.
        if not unverified_texts:
            print(f"INFO: `{table_name}` 테이블에 더 이상 검증할 텍스트가 없습니다.")
            break
        
        print(f"INFO: {len(unverified_texts)}개의 텍스트를 검증합니다.")
        
        # 3. 각 텍스트를 병렬로 검증합니다.
        verification_results = verify_one_text_task.map(
            unverified_texts,
            template_string=prompt_template_string
        )
        
        # 4. 검증 결과를 DB에 업데이트합니다.
        update_db_status_task(
            verification_results, 
            db_url=DATABASE_URL, 
            table_name=table_name
        )
    # --- ▲▲▲ [수정된 부분 끝] ▲▲▲ ---

    print(f"🏁 Flow 종료: `{table_name}` 테이블 검증 완료")

if __name__ == "__main__":
    text_verification_flow(table_name="generated_texts")
    text_verification_flow(table_name="contextual_generated_texts")