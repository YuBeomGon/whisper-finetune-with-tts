# dataops/scripts/10_extract_golden_keywords.py
"""
PostgreSQL `documents` 테이블에 저장된 공식 스크립트 텍스트를 읽어와,
vLLM을 이용해 핵심 키워드(Golden Dictionary)를 추출합니다.

- 설정: conf/.env
- 프롬프트: prompts/keyword_extraction.yaml

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.10_extract_golden_keywords
"""
import os
import json
import yaml
import requests
import pandas as pd
from sqlalchemy import create_engine
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

# --- ⚙️ 1. 설정 및 초기화 ---

# .env 파일에서 환경변수 로드
try:
    dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
    load_dotenv(dotenv_path=dotenv_path)
    print("✅ .env 파일 로드 성공")
except Exception as e:
    print(f"⚠️ .env 파일 로드 실패: {e}")

# vLLM 설정
VLLM_API_URL = os.getenv("VLLM_API_URL")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME")

# DB 설정
DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)
TARGET_TABLE_NAME = "keywords"

# 프롬프트 템플릿 경로
PROMPT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "keyword_extraction.yaml"


# --- 헬퍼 함수 ---

def load_scripts_from_db(engine):
    """DB에서 공식 스크립트 텍스트를 모두 불러옵니다."""
    print("INFO: DB에서 공식 스크립트 로딩 중...")
    query = "SELECT content FROM documents WHERE source_type = 'official_script'"
    df = pd.read_sql(query, engine)
    print(f"INFO: 총 {len(df)}개의 스크립트 문서를 로드했습니다.")
    return df['content'].tolist()

def chunk_text_by_lines(text, lines_per_chunk=5):
    """텍스트를 줄바꿈 기준으로 나눈 뒤, N줄씩 묶어 청크를 만듭니다."""
    lines = text.splitlines()
    for i in range(0, len(lines), lines_per_chunk):
        chunk = "\n".join(lines[i:i + lines_per_chunk])
        if chunk.strip():
            yield chunk

def load_prompt_template(path):
    """YAML 프롬프트 템플릿 파일을 로드합니다."""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def get_keywords_from_llm(text_chunk, prompt_template):
    """설계된 프롬프트를 사용해 vLLM API를 호출하고 키워드를 추출합니다."""
    
    # 템플릿의 각 섹션을 조합하여 최종 프롬프트 구성
    full_prompt_parts = []
    for key, value in prompt_template.items():
        if key == 'input_template':
             # input_template의 placeholder를 실제 청크로 채움
            full_prompt_parts.append(value.format(text_chunk=text_chunk))
        elif isinstance(value, list):
            formatted_list = "\n".join([f"- {item}" for item in value])
            full_prompt_parts.append(f"{key}:\n{formatted_list}")
        else:
            full_prompt_parts.append(f"{key}: {value}")
            
    final_prompt = "\n\n".join(full_prompt_parts)
    
    payload = {
        "model": VLLM_MODEL_NAME,
        "messages": [{"role": "user", "content": final_prompt}],
        "temperature": 0.0,
        "max_tokens": 1024
    }
    
    try:
        response = requests.post(VLLM_API_URL, json=payload, timeout=180)
        if response.status_code == 200:
            result = response.json()
            json_response_str = result['choices'][0]['message']['content']
            
            if "```json" in json_response_str:
                json_response_str = json_response_str.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
            json_response_str = json_response_str.strip()

            return json.loads(json_response_str)
        else:
            print(f"API Error: {response.status_code}, {response.text}")
            return []
    except Exception as e:
        print(f"An exception occurred: {e}")
        return []

# --- 🚀 2. 메인 실행 로직 ---

def main():
    """메인 파이프라인을 실행합니다."""
    
    prompt_template = load_prompt_template(PROMPT_TEMPLATE_PATH)
    all_scripts = load_scripts_from_db(DB_ENGINE)
    
    golden_keywords = set()
    api_call_count = 0

    print("\nINFO: 키워드 추출을 시작합니다...")
    for i, script in tqdm(enumerate(all_scripts[2:]), desc="Processing documents"):
        try:
            chunks = list(chunk_text_by_lines(script))
            for chunk in chunks[:]:
                keywords = get_keywords_from_llm(chunk, prompt_template)
                if keywords:
                    golden_keywords.update(keywords)
                
                # 10번 호출할 때마다 중간 결과 확인
                if api_call_count % 10 == 0:
                    print(f"\n--- Progress Update (after {api_call_count} API calls) ---")
                    print(f"Current unique keywords found: {len(golden_keywords)}")
                    print(f"Current unique keywords found: {list(golden_keywords)[:10]}")
                    
                api_call_count += 1
        except Exception as e:
            print(f"Error processing script: {e} at index {i}")
            continue

    print("\n\n🎉 키워드 추출 완료!")
    print(f"총 {len(golden_keywords)}개의 고유 키워드를 찾았습니다.")
    
    # 최종 결과를 정렬하여 출력
    sorted_keywords = sorted(list(golden_keywords))
    print("\n--- 최종 키워드 목록 (일부 샘플) ---")
    print(sorted_keywords[:100])
    
    # To-Do: 나중에 아래 주석을 풀고 DB에 저장하는 로직을 활성화
    if not golden_keywords:
        print("INFO: 새로 추가할 키워드가 없어 DB 저장을 건너뜁니다.")
        return

    print(f"\nINFO: 추출된 키워드를 PostgreSQL '{TARGET_TABLE_NAME}' 테이블에 저장합니다...")
    
    # 1. Set을 DataFrame으로 변환
    df_keywords = pd.DataFrame(list(golden_keywords), columns=['keyword'])
    
    # 2. SQLAlchemy의 text 객체를 사용하기 위해 import
    from sqlalchemy import text

    try:
        with DB_ENGINE.connect() as connection:
            # 3. 트랜잭션 시작 (안정성을 위해)
            with connection.begin():
                # 4. DataFrame을 DB의 임시 테이블로 빠르게 전송
                df_keywords.to_sql(
                    'temp_keywords_to_insert', 
                    con=connection, 
                    if_exists='replace', 
                    index=False
                )
                
                # 5. ON CONFLICT DO NOTHING 구문으로 중복 키워드는 무시하고 새 키워드만 INSERT
                insert_sql = text("""
                    INSERT INTO keywords (keyword)
                    SELECT keyword FROM temp_keywords_to_insert
                    ON CONFLICT (keyword) DO NOTHING;
                """)
                connection.execute(insert_sql)
                
            print("✅ DB 저장 완료! 새로운 키워드가 성공적으로 추가되었습니다.")

    except Exception as e:
        print(f"❌ DB 저장 중 오류 발생: {e}")

if __name__ == "__main__":
    main()