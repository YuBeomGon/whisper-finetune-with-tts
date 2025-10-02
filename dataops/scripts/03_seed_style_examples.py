# dataops/scripts/03_seed_style_examples.py
"""
data/seeds/style_examples.txt 파일을 읽어,
PostgreSQL `style_examples` 테이블에 예시 문장 데이터를 주입(seed)합니다.
이미 존재하는 문장은 중복 저장하지 않습니다.

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.03_seed_style_examples
"""
import os
import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
from dotenv import load_dotenv

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)

SEED_FILE_PATH = "data/seeds/style_examples.txt"
TARGET_TABLE_NAME = "style_examples"

def seed_style_examples():
    """텍스트 파일의 문장을 읽어 DB에 중복 없이 저장합니다."""
    
    # 1. 텍스트 파일 읽기
    print(f"INFO: '{SEED_FILE_PATH}' 파일에서 샘플 문장을 읽습니다...")
    try:
        with open(SEED_FILE_PATH, 'r', encoding='utf-8') as f:
            # 한 줄씩 읽어서 앞뒤 공백 제거, 비어있지 않은 줄만 리스트에 추가
            lines = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"❌ 오류: '{SEED_FILE_PATH}' 파일을 찾을 수 없습니다.")
        return

    if not lines:
        print("INFO: 파일에 내용이 없어 DB 저장을 건너뜁니다.")
        return

    # 2. DataFrame으로 변환
    df_examples = pd.DataFrame(lines, columns=['content'])
    print(f"INFO: 총 {len(df_examples)}개의 문장을 DB에 저장하려고 시도합니다.")

    # 3. DB에 중복 방지하며 저장 (Upsert)
    try:
        with DB_ENGINE.connect() as connection:
            with connection.begin(): # 트랜잭션 시작
                # 임시 테이블로 데이터 전송
                df_examples.to_sql(
                    'temp_style_examples',
                    con=connection,
                    if_exists='replace',
                    index=False
                )
                
                # ON CONFLICT DO NOTHING 구문으로 중복(UNIQUE 제약조건 위반)은 무시
                upsert_sql = text(f"""
                    INSERT INTO {TARGET_TABLE_NAME} (content)
                    SELECT content FROM temp_style_examples
                    ON CONFLICT (content) DO NOTHING;
                """)
                result = connection.execute(upsert_sql)
                
            print(f"✅ DB 저장 완료! {result.rowcount}개의 새로운 문장이 추가되었습니다.")

    except Exception as e:
        print(f"❌ DB 저장 중 오류 발생: {e}")

if __name__ == "__main__":
    seed_style_examples()