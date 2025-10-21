# dataops/dag/keyword_text_generation_flow.py
"""
[Prefect Flow] 키워드 기반 텍스트 생성 파이프라인
"""
import os
import re
import json
import yaml
import random
import requests
import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from typing import List, Dict, Any, Tuple

# --- ⚙️ 1. 설정 및 초기화 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

VLLM_API_URL = os.getenv("VLLM_API_URL")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")
DATABASE_URL = os.getenv("DATABASE_URL")
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "text_generation.yaml"
RESPONSE_SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "text_generation_response.schema.json"
TARGET_TABLE_NAME = "generated_texts"

from prefect import flow, task
from prefect.cache_policies import NO_CACHE


# --- 헬퍼 함수 (Task가 아닌 일반 함수) ---
def generate_sentence(prompt_template, selected_keywords, style_example, guided_schema, cfg):
    full_prompt_parts = []
    for key, value in prompt_template.items():
        if key == 'input_template':
            full_prompt_parts.append(value.format(style_example=style_example, keywords=', '.join(selected_keywords)))
        elif isinstance(value, list):
            formatted_list = "\n".join([f"- {item}" for item in value])
            full_prompt_parts.append(f"{key}:\n{formatted_list}")
        else:
            full_prompt_parts.append(f"{key}: {value}")
    final_prompt = "\n\n".join(full_prompt_parts)

    payload = { "model": VLLM_MODEL_NAME, 
                "messages": [{"role": "user", "content": final_prompt}], 
                "temperature": cfg.get('temperature', 0.8), 
                "max_tokens": cfg.get('max_tokens', 1024),
                # "guided_json": guided_schema,
                }
    
    try:
        response = requests.post(VLLM_API_URL, json=payload, timeout=120)
        if response.status_code == 200:
            response_content = response.json()['choices'][0]['message']['content'].strip()
            
            if "```json" in response_content:
                response_content = response_content.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
            response_content = response_content.strip()

            # JSON 문자열을 파이썬 딕셔너리로 변환하여 반환
            try:
                return json.loads(response_content)
            except json.JSONDecodeError:
                print(f"JSON 파싱 실패! LLM 응답: '{response_content}'")
                return None
        else:
            print(f"API Error: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"Exception during API call: {e}")
        return None
    
def is_valid_pron_text(text: str) -> bool:
    """
    주어진 텍스트에 오직 한글, 지정된 구두점, 공백만 있는지 확인합니다.
    숫자나 영문 등 다른 문자가 발견되면 False를 반환합니다.
    """
    # 허용할 문자: 한글(자음, 모음, 완성형), 공백, 그리고 기본적인 구두점(.,?!)
    # [수정]: 허용 문자에서 숫자(0-9)를 제외했습니다.
    pattern = r"[^ㄱ-ㅎㅏ-ㅣ가-힣.,?!\s]"
    
    match = re.search(pattern, text)
    
    if match:
        # 허용되지 않는 문자가 발견된 경우
        print(f"⚠️ Invalid character found in pron_text: '{match.group()}' in text: '{text[:70]}...'")
        return False
    
    # 모든 문자가 허용된 집합에 속하는 경우
    return True        

def contains_unwanted_chars(text: str) -> bool:
    """
    주어진 텍스트에 중국어나 일본어 등 원치 않는 문자가 있는지 확인합니다.
    발견되면 True, 그렇지 않으면 False를 반환합니다.
    """
    # CJK Unified Ideographs (중국어) + Hiragana/Katakana (일본어) 범위
    pattern = r"[\u4e00-\u9fff\u3040-\u30ff]"
    
    match = re.search(pattern, text)
    
    if match:
        print(f"⚠️ Unwanted character found: '{match.group()}' in text: '{text[:70]}...'")
        return True
    
    return False    

def save_batch_to_db(records: list, engine, table_name: str):
    """주어진 레코드 목록을 데이터베이스 테이블에 저장합니다."""
    if not records:
        return
    
    print(f"\nINFO: {len(records)}개의 레코드를 DB에 저장합니다 (Batch save)...")
    df_to_insert = pd.DataFrame(records)
    
    try:
        with engine.connect() as connection:
            df_to_insert.to_sql(
                table_name,
                con=connection,
                if_exists='append',
                index=False
            )
        print(f"✅ Batch 저장 완료!")
    except Exception as e:
        print(f"❌ Batch 저장 중 오류 발생: {e}")    

# --- 💧 Tasks: 기존 함수들을 @task 데코레이터로 감쌉니다 ---

@task(name="Load Keywords", cache_policy=NO_CACHE)
def load_keywords_task(db_url: str) -> List[str]:
    print("INFO: DB에서 키워드 로딩 중...")
    engine = create_engine(db_url)
    df = pd.read_sql("SELECT keyword FROM keywords", engine)
    return df['keyword'].tolist()

@task(name="Load Style Examples", cache_policy=NO_CACHE)
def load_style_examples_task(db_url: str) -> List[Tuple[int, str]]:
    print("INFO: DB에서 스타일 예시 문장 로딩 중...")
    engine = create_engine(db_url)
    query = "SELECT example_id, content FROM style_examples WHERE is_active = TRUE"
    df = pd.read_sql(query, engine)
    return list(df.itertuples(index=False, name=None))

@task(name="Generate & Verify Text", retries=2, retry_delay_seconds=10)
def generate_and_verify_task(
    keywords: List[str], 
    examples: List[Tuple[int, str]], 
    cfg: dict
) -> List[Dict[str, Any]]:
    """텍스트를 생성하고, 배치 단위로 QC 및 DB 저장을 수행합니다."""
    
    with open(PROMPT_TEMPLATE_PATH, 'r', encoding='utf-8') as f:
        prompt_template = yaml.safe_load(f)
    with open(RESPONSE_SCHEMA_PATH, 'r', encoding='utf-8') as f:
        guided_schema = json.load(f)
    records_to_insert = []
    
    num_to_generate = cfg.get('num_samples', 200)
    
    for _ in tqdm(range(num_to_generate), desc="Generating & Verifying sentences"):
        # num_keywords = random.randint(1, 2)
        num_keywords = 1 if random.random() < 0.75 else 2
        selected_keywords = random.sample(keywords, k=min(num_keywords, len(keywords)))
        selected_example_id, selected_example_content = random.choice(examples)
        
        generated_json = generate_sentence(prompt_template, selected_keywords, selected_example_content, guided_schema, cfg)
        
        if generated_json:
            creative_sentence = generated_json.get('creative_text')
            pron_sentence = generated_json.get('pronunciation_text')

            if (creative_sentence and pron_sentence and
                not contains_unwanted_chars(creative_sentence) and 
                is_valid_pron_text(pron_sentence)):
                
                records_to_insert.append({
                    "content": creative_sentence, "pron_text": pron_sentence,
                    "used_keywords": selected_keywords,
                    "reference_example_id": selected_example_id,
                    "model_name": VLLM_MODEL_NAME,
                })

        # BATCH_SIZE에 도달하면 DB에 저장하고 리스트를 비웁니다.
        if len(records_to_insert) >= cfg.get('batch_size', 100):
            save_batch_to_db(records_to_insert, create_engine(DATABASE_URL), TARGET_TABLE_NAME)
            records_to_insert = []
    
    # 루프가 끝난 후, 남아있는 레코드들을 마저 저장합니다.
    if records_to_insert:
        save_batch_to_db(records_to_insert, create_engine(DATABASE_URL), TARGET_TABLE_NAME)

    print("\n🎉 모든 문장 생성 및 저장 작업 완료!")

    
# =================================================================
# --- 🌊 3. Task들을 연결하는 @flow(DAG) 정의 ---
# =================================================================
# @flow 데코레이터는 이 함수가 '코스 요리 계획서'임을 알려줍니다.    

@flow(name="Keyword-Based Text Generation Pipeline")
def keyword_text_generation_flow(cfg: dict):
    print("🚀 Flow 시작: 키워드 기반 텍스트 생성 파이프라인")
    
    # DB URL을 각 Task에 명시적으로 전달
    keywords = load_keywords_task(DATABASE_URL)
    examples = load_style_examples_task(DATABASE_URL)
    
    # generate_and_verify_task는 내부적으로 DB 저장을 수행하므로 별도의 save task가 필요 없음
    generate_and_verify_task(keywords, examples, cfg)
    
    print("🏁 Flow 종료.")


if __name__ == "__main__":
    keyword_text_generation_flow()