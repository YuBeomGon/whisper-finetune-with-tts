# dataops/dag/contextual_text_generation_flow.py
"""
[Prefect Flow] 문맥 기반 텍스트 생성 파이프라인
"""
import os, json, yaml, random, requests, pandas as pd
from sqlalchemy import create_engine
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from prefect import task, flow
from prefect.cache_policies import NO_CACHE
from typing import List, Dict, Any, Tuple

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)
VLLM_API_URL = os.getenv("VLLM_API_URL")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")
DATABASE_URL = os.getenv("DATABASE_URL")
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "contextual_text_generation.yaml"
RESPONSE_SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "contextual_text_generation_response.schema.json"

TARGET_TABLE_NAME = "contextual_generated_texts"

# --- 💧 Tasks ---

@task(name="Load Documents", cache_policy=NO_CACHE)
def load_documents_task(db_url: str) -> List[Tuple[int, str]]:
    print("INFO: DB에서 문서 로딩 중...")
    engine = create_engine(db_url)
    query = "SELECT document_id, content FROM documents WHERE source_type = 'official_script'"
    df = pd.read_sql(query, engine)
    return list(df.itertuples(index=False, name=None))

@task(name="Generate Contextual Text Batch", retries=2, retry_delay_seconds=10)
def generate_contextual_text_task(documents: List[Tuple[int, str]], cfg: dict):
    num_to_generate = cfg.get('num_samples', 200)
    print(f"INFO: 총 {num_to_generate}개의 샘플 생성을 시작합니다.")
    
    with open(PROMPT_TEMPLATE_PATH, 'r', encoding='utf-8') as f:
        template_string = f.read()
        
    with open(RESPONSE_SCHEMA_PATH, 'r', encoding='utf-8') as f:
        guided_schema = json.load(f)

    all_lines_with_id = []
    for doc_id, content in documents:
        for line in content.splitlines():
            if len(line.strip()) >= 20:
                all_lines_with_id.append((doc_id, line))

    if len(all_lines_with_id) < 2:
        print("❌ 오류: 컨텍스트를 만들기에 유효한 문장이 부족합니다.")
        return

    records_to_insert = []
    for _ in tqdm(range(num_to_generate), desc="Generating contextual sentences"):
        start_index = random.randint(0, len(all_lines_with_id) - 2)
        doc_id1, line1 = all_lines_with_id[start_index]
        doc_id2, line2 = all_lines_with_id[start_index + 1]
        
        if doc_id1 != doc_id2: continue # 다른 문서의 문장이면 건너뛰기

        source_doc_id = doc_id1 
        context_chunk = f"{line1}\n{line2}"

        final_prompt = template_string.format(context_chunk=context_chunk)
        payload = {"model": VLLM_MODEL_NAME, 
                    "messages": [{"role": "user", "content": final_prompt}], 
                    "temperature": cfg.get('temperature', 0.8), 
                    "max_tokens": cfg.get('max_tokens', 1024),
                    # "guided_json": guided_schema,
                    }
        
        try:
            response = requests.post(VLLM_API_URL, json=payload, timeout=180)
            if response.status_code == 200:
                content = response.json()['choices'][0]['message']['content'].strip()
                if "```json" in content:
                    content = content.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
                
                generated_variants = json.loads(content)
                for variant in generated_variants:
                    records_to_insert.append({
                        "source_document_id": source_doc_id, "source_context": context_chunk,
                        "content": variant.get("content"), "pron_text": variant.get("pron_text"),
                        "generation_type": variant.get("type"), "model_name": VLLM_MODEL_NAME,
                    })
        except Exception as e:
            print(f"WARN: API 호출/파싱 에러. 건너뜁니다. 에러: {e}")

        if len(records_to_insert) >= cfg.get('batch_size', 100) * 3:
            save_batch_to_db(records_to_insert, create_engine(DATABASE_URL), TARGET_TABLE_NAME)
            records_to_insert = []

    if records_to_insert:
        save_batch_to_db(records_to_insert, create_engine(DATABASE_URL), TARGET_TABLE_NAME)

def save_batch_to_db(records: list, engine, table_name: str):
    if not records: return
    df = pd.DataFrame(records)
    try:
        with engine.connect() as connection:
            df.to_sql(table_name, con=connection, if_exists='append', index=False)
        print(f"\n✅ Batch 저장 완료! {len(records)}개 레코드 저장됨.")
    except Exception as e:
        print(f"❌ Batch 저장 중 오류 발생: {e}")

# --- 🌊 Flow ---
@flow(name="Contextual Text Generation")
def contextual_text_generation_flow(cfg: dict):
    print("🚀 Flow 시작: 문맥 기반 텍스트 생성")
    documents = load_documents_task(DATABASE_URL)
    generate_contextual_text_task(documents, cfg)
    print("🏁 Flow 종료.")

if __name__ == "__main__":
    contextual_text_generation_flow()