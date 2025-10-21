# dataops/scripts/15_build_error_types.py
"""
수작업으로 생성한 STT 오류 교정 목록(wrong_keywords)과
실제 전사 파일(.srt)을 매칭하여, 각 오류의 출처(파일, 시간)를 찾아내고
'stt_error_dictionary' DB 테이블에 저장합니다.

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.13_build_error_types
"""
import os
import re
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.postgresql import ARRAY, TEXT
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from collections import defaultdict

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)
DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)
TARGET_TABLE_NAME = "stt_error_types"

# --- 1. 수작업으로 생성한 오류 교정 목록 ---

from data.raw.mis_keywords import wrong_keywords

# --- 헬퍼 함수 ---
_PUNCT_REGEX = re.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~“”‘’…—–·ㆍ、。，．：；（）【】［］｛｝「」『』〈〉《》！？]""")

def normalize_for_search(s: str) -> str:
    """비교를 위해 구두점을 제거하고 공백을 정규화합니다."""
    if not isinstance(s, str): return ""
    s = _PUNCT_REGEX.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# --- 🚀 메인 실행 로직 ---
def main():
    # 1. DB에서 전사 데이터 로드
    print("INFO: 'transcript_segments' 테이블에서 모든 전사 데이터를 로딩합니다...")
    try:
        df_segments = pd.read_sql("SELECT source_file, start_sec, content FROM transcript_segments", DB_ENGINE)
        df_segments['normalized_content'] = df_segments['content'].apply(normalize_for_search)
        print(f"✅ {len(df_segments)}개의 세그먼트를 로드했습니다.")
    except Exception as e:
        print(f"❌ DB 조회 실패: {e}")
        return
        
    # --- ▼▼▼ [핵심 로직 변경] ▼▼▼ ---

    # 2. 먼저 wrong_keywords를 (오인식, 교정) 쌍으로 모두 그룹화
    print("\nINFO: 수작업 데이터를 (오인식, 교정) 쌍으로 그룹화합니다...")
    aggregated_data = defaultdict(lambda: {"sentences": []})
    for mis, cor, sent in tqdm(wrong_keywords, desc="Grouping keywords"):
        if "(추정)" in cor: continue
        aggregated_data[(mis, cor)]["sentences"].append(sent)

    # 3. 그룹화된 데이터를 기반으로 DB에 저장할 최종 레코드 생성 (출처 검색 포함)
    print("\nINFO: 각 그룹에 대해 출처를 검색하고 최종 데이터를 만듭니다...")
    records_to_insert = []
    for (mis, cor), data in tqdm(aggregated_data.items(), desc="Searching sources"):
        
        # 각 문장에 대한 출처 정보를 저장할 리스트 초기화
        source_files = []
        context_timestamps = []
        
        # 현재 그룹에 속한 모든 문장에 대해 출처 검색
        for sent in data["sentences"]:
            normalized_sent = normalize_for_search(sent)
            match = df_segments[df_segments['normalized_content'].str.contains(normalized_sent, na=False)]
            
            if not match.empty:
                found_row = match.iloc[0]
                source_files.append(found_row['source_file'])
                context_timestamps.append(str(found_row['start_sec']))
            else:
                # 출처를 못 찾으면 None (NULL) 추가
                source_files.append(None)
                context_timestamps.append(None)

        records_to_insert.append({
            "misrecognized_term": mis,
            "corrected_term": cor,
            "context_sentences": data["sentences"],
            "source_files": source_files,
            "context_timestamps": context_timestamps,
        })
    # --- ▲▲▲ [핵심 로GIT 변경 끝] ▲▲▲ ---

    # 4. DB에 Upsert
    if not records_to_insert:
        print("\nINFO: DB에 저장할 데이터가 없습니다.")
        return
        
    print(f"\n💾 {len(records_to_insert)}개의 오류 유형을 DB에 저장합니다...")
    df_to_insert = pd.DataFrame(records_to_insert)
    
    try:
        with DB_ENGINE.connect() as connection:
            with connection.begin():
                dtype_mapping = {
                    'context_sentences': ARRAY(TEXT),
                    'source_files': ARRAY(TEXT),
                    'context_timestamps': ARRAY(TEXT)
                }
                
                df_to_insert.to_sql(
                    'temp_error_types', 
                    con=connection, 
                    if_exists='replace', 
                    index=False,
                    dtype=dtype_mapping
                )

                upsert_sql = text(f"""
                    INSERT INTO {TARGET_TABLE_NAME} (misrecognized_term, corrected_term, context_sentences, source_files, context_timestamps)
                    SELECT misrecognized_term, corrected_term, context_sentences, source_files, context_timestamps
                    FROM temp_error_types
                    ON CONFLICT (misrecognized_term, corrected_term) DO UPDATE SET
                        context_sentences = EXCLUDED.context_sentences,
                        source_files = EXCLUDED.source_files,
                        context_timestamps = EXCLUDED.context_timestamps;
                """)
                connection.execute(upsert_sql)
            print(f"✅ DB 저장 완료!")
    except Exception as e:
        print(f"❌ DB 저장 중 오류 발생: {e}")

if __name__ == "__main__":
    main()