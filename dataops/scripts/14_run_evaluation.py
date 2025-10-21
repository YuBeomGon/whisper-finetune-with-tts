# dataops/scripts/14_run_evaluation.py
"""
`stt_error_types`에 정의된 모든 키워드 쌍에 대해,
특정 모델 버전의 전체 전사 파일(`transcript_segments` 테이블)에서
각 키워드의 등장 빈도를 계산하고, `stt_evaluation_counts` 테이블에 저장합니다.

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.14_run_evaluation
"""
import os
import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
import argparse

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)
DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)

TARGET_TABLE_NAME = "stt_evaluation_counts"
ERROR_DICT_TABLE = "stt_error_types"
TRANSCRIPTS_TABLE = "transcript_segments"

# --- 🚀 메인 실행 로직 ---
def main(model_version: str):
    # 1. 오류 사전 로드
    print("INFO: DB에서 오류 사전을 로딩합니다...")
    try:
        error_df = pd.read_sql(f"SELECT error_id, misrecognized_term, corrected_term FROM {ERROR_DICT_TABLE}", DB_ENGINE)
        error_pairs = list(error_df.itertuples(index=False, name=None))
    except Exception as e:
        print(f"❌ '{ERROR_DICT_TABLE}' 테이블 조회 실패: {e}")
        return

    # 2. 전사 데이터 로드
    print(f"INFO: '{TRANSCRIPTS_TABLE}' 테이블에서 '{model_version}' 버전의 전사 데이터를 로딩합니다...")
    try:
        query = text(f"SELECT source_file, string_agg(content, ' ') as full_text FROM {TRANSCRIPTS_TABLE} WHERE model_version = :model_version GROUP BY source_file;")
        transcripts_df = pd.read_sql(query, DB_ENGINE, params={"model_version": model_version})
        if transcripts_df.empty:
            print(f"⚠️ 경고: '{model_version}' 버전에 해당하는 전사 데이터가 없습니다.")
            return
    except Exception as e:
        print(f"❌ '{TRANSCRIPTS_TABLE}' 테이블 조회 실패: {e}")
        return

    print(f"✅ {len(error_pairs)}개의 오류 유형과 {len(transcripts_df)}개의 전사 파일을 찾았습니다.")

    # 3. 빈도수 계산
    records_to_insert = []
    print("\nINFO: 각 파일별 키워드 빈도수 계산을 시작합니다...")
    
    for _, row in tqdm(transcripts_df.iterrows(), total=len(transcripts_df), desc="Processing transcripts"):
        source_file, full_text = row['source_file'], row['full_text']
        
        for error_id, mis_term, cor_term in error_pairs:
            mis_count = full_text.count(mis_term)
            cor_count = full_text.count(cor_term)
            
            if mis_count > 0 or cor_count > 0:
                # --- ▼▼▼ [핵심 수정사항] ▼▼▼ ---
                # misrecognized_term과 corrected_term을 레코드에 추가합니다.
                records_to_insert.append({
                    "error_id": error_id,
                    "source_file": source_file,
                    "model_version": model_version,
                    "misrecognized_term": mis_term,
                    "corrected_term": cor_term,
                    "misrecognized_count": mis_count,
                    "corrected_count": cor_count,
                })
                # --- ▲▲▲ [핵심 수정사항 끝] ▲▲▲ ---

    # 4. DB에 Upsert
    if not records_to_insert:
        print("\nINFO: DB에 저장할 카운트 데이터가 없습니다.")
        return
        
    print(f"\n💾 {len(records_to_insert)}개의 평가 결과를 DB에 저장합니다...")
    df_to_insert = pd.DataFrame(records_to_insert)

    try:
        with DB_ENGINE.connect() as connection:
            with connection.begin():
                df_to_insert.to_sql('temp_eval_counts', con=connection, if_exists='replace', index=False)
                
                # --- ▼▼▼ [핵심 수정사항] ▼▼▼ ---
                # INSERT 구문에도 새로운 컬럼들을 추가합니다.
                upsert_sql = text(f"""
                    INSERT INTO {TARGET_TABLE_NAME} (error_id, source_file, model_version, misrecognized_term, corrected_term, misrecognized_count, corrected_count)
                    SELECT error_id, source_file, model_version, misrecognized_term, corrected_term, misrecognized_count, corrected_count
                    FROM temp_eval_counts
                    ON CONFLICT (source_file, model_version, error_id) DO UPDATE SET
                        misrecognized_term = EXCLUDED.misrecognized_term,
                        corrected_term = EXCLUDED.corrected_term,
                        misrecognized_count = EXCLUDED.misrecognized_count,
                        corrected_count = EXCLUDED.corrected_count;
                """)
                # --- ▲▲▲ [핵심 수정사항 끝] ▲▲▲ ---

                result = connection.execute(upsert_sql)
            print(f"✅ DB 저장 완료! {result.rowcount}개의 행이 영향을 받았습니다.")
    except Exception as e:
        print(f"❌ DB 저장 중 오류 발생: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-version", default="deepdml/faster-whisper-large-v3-turbo-ct2", help="분석할 STT 모델의 버전")
    args = parser.parse_args()
    main(model_version=args.model_version)