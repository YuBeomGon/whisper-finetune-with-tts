# dataops/scripts/20_gen_text_via_vllm.py
"""
DB에 저장된 '키워드'와 '스타일 예시'를 바탕으로, vLLM을 이용해 새로운
상담 문장을 대량 생성합니다. 생성된 결과와 이력은 `generated_texts` 테이블에 저장됩니다.

- 설정: conf/.env
- 프롬프트: prompts/text_generation.yaml

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.20_gen_text_via_vllm
"""
import os
import json
import re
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
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "text_generation.yaml"
RESPONSE_SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "text_generation_response.schema.json"

# 생성할 문장 개수
NUM_SENTENCES_TO_GENERATE = 600
BATCH_SIZE = 200
TARGET_TABLE_NAME = "generated_texts"


# --- 헬퍼 함수 ---

def load_keywords_from_db(engine):
    """DB에서 모든 키워드를 불러옵니다."""
    print("INFO: DB에서 키워드 로딩 중...")
    df = pd.read_sql("SELECT keyword FROM keywords", engine)
    return df['keyword'].tolist()

def load_style_examples_from_db(engine):
    """DB에서 스타일 예시 문장과 ID를 모두 불러옵니다."""
    print("INFO: DB에서 스타일 예시 문장 로딩 중...")
    query = "SELECT example_id, content FROM style_examples WHERE is_active = TRUE"
    df = pd.read_sql(query, engine)
    return list(df.itertuples(index=False, name=None))

def load_prompt_template(path):
    """YAML 프롬프트 템플릿 파일을 로드합니다."""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def generate_sentence(prompt_template, selected_keywords, style_example, guided_schema):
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
                "temperature": 0.8, 
                "max_tokens": 256,
                "guided_json": guided_schema,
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
    
# 헬퍼 함수 섹션에 이 함수를 추가합니다.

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

# --- 🚀 2. 메인 실행 로직 ---

def main():
    # 1. DB에서 필요한 데이터 로드
    prompt_template = load_prompt_template(PROMPT_TEMPLATE_PATH)
    with open(RESPONSE_SCHEMA_PATH, 'r', encoding='utf-8') as f:
        guided_schema = json.load(f)
    keywords_list = load_keywords_from_db(DB_ENGINE)
    style_examples_list = load_style_examples_from_db(DB_ENGINE)
    
    if not keywords_list or not style_examples_list:
        print("❌ 오류: 키워드 또는 스타일 예시 문장이 DB에 없습니다. 이전 스크립트를 먼저 실행해주세요.")
        return

    print(f"\nINFO: 총 {NUM_SENTENCES_TO_GENERATE}개의 문장 생성을 시작합니다.")
    
    records_to_insert = []
    for i, _ in tqdm(enumerate(range(NUM_SENTENCES_TO_GENERATE)), desc="Generating sentences"):
        # 2. 이번 생성에 사용할 입력값 랜덤 선택
        num_keywords = 1 if random.random() < 0.75 else 2
        selected_keywords = random.sample(keywords_list, k=min(num_keywords, len(keywords_list)))
        selected_example_id, selected_example_content = random.choice(style_examples_list)
        
        # 3. LLM으로 문장 생성
        generated_json = generate_sentence(prompt_template, selected_keywords, selected_example_content, guided_schema)
        
        if i % 10 == 0:
            print(f"INFO: {i}번째 문장 생성 완료: {generated_json}")
        
        
        if generated_json:
            creative_sentence = generated_json.get('creative_text')
            pron_sentence = generated_json.get('pronunciation_text')

        # 1. creative_text와 pron_text가 모두 존재하는지 확인
        # 2. creative_text에 중국어 등 원치 않는 문자가 없는지 확인
        # 3. pron_text가 TTS 가능한 문자(한글/구두점/공백)로만 이루어져 있는지 확인
        if (creative_sentence and pron_sentence and
            not contains_unwanted_chars(creative_sentence) and 
            is_valid_pron_text(pron_sentence)):
                records_to_insert.append({
                    "content": creative_sentence,
                    "pron_text": pron_sentence, # <-- pron_text 추가
                    "used_keywords": selected_keywords,
                    "reference_example_id": selected_example_id,
                    "model_name": VLLM_MODEL_NAME,
                })
                
        # BATCH_SIZE에 도달하면 DB에 저장하고 리스트를 비웁니다.
        if len(records_to_insert) >= BATCH_SIZE:
            save_batch_to_db(records_to_insert, DB_ENGINE, TARGET_TABLE_NAME)
            records_to_insert = [] # 리스트 초기화                
        
    # 루프가 끝난 후, BATCH_SIZE 미만으로 남아있는 레코드들을 마저 저장합니다.
    if records_to_insert:
        save_batch_to_db(records_to_insert, DB_ENGINE, TARGET_TABLE_NAME)
        
    print("\n🎉 모든 문장 생성 및 저장 작업 완료!")


if __name__ == "__main__":
    main()