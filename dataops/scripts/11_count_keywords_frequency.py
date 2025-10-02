# dataops/scripts/11_count_keywords_frequency.py
"""
`documents` 테이블의 모든 공식 스크립트 내용을 읽어, `keywords` 테이블에 있는
각 키워드의 출현 빈도(frequency)를 계산하고 DB를 업데이트합니다.

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.11_count_keywords_frequency
"""
import os
import pandas as pd
from sqlalchemy import create_engine, text, table, column
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)

def load_keywords(engine):
    """DB에서 모든 키워드를 불러옵니다."""
    print("INFO: DB에서 키워드 로딩 중...")
    df = pd.read_sql("SELECT keyword_id, keyword FROM keywords", engine)
    print(f"INFO: 총 {len(df)}개의 키워드를 로드했습니다.")
    return df['keyword'].tolist()

def load_documents(engine):
    """DB에서 모든 공식 스크립트 텍스트를 불러옵니다."""
    print("INFO: DB에서 문서 로딩 중...")
    query = "SELECT content FROM documents WHERE source_type = 'official_script'"
    df = pd.read_sql(query, engine)
    print(f"INFO: 총 {len(df)}개의 문서를 로드했습니다.")
    return df['content'].tolist()

def main():
    """메인 파이프라인을 실행합니다."""
    
    keywords_list = load_keywords(DB_ENGINE)
    documents_list = load_documents(DB_ENGINE)
    
    if not keywords_list or not documents_list:
        print("❌ 오류: 키워드 또는 문서가 없습니다. 이전 스크립트를 먼저 실행해주세요.")
        return

    # 1. 모든 문서를 하나의 거대한 텍스트(corpus)로 합칩니다.
    print("\nINFO: 모든 문서를 하나의 텍스트로 결합합니다...")
    giant_corpus = "\n".join(documents_list)
    print(f"INFO: 총 {len(giant_corpus):,}자 텍스트 준비 완료.")

    # 2. 각 키워드의 빈도를 계산합니다.
    print("\nINFO: 키워드 빈도수 계산을 시작합니다...")
    keyword_counts = {}
    for keyword in tqdm(keywords_list, desc="Counting keywords"):
        count = giant_corpus.count(keyword)
        keyword_counts[keyword] = count
    
    print("INFO: 빈도수 계산 완료.")

    # 3. 계산된 빈도를 DB에 일괄 업데이트 (Bulk Update)
    print("\nINFO: 계산된 빈도를 데이터베이스에 업데이트합니다...")
    
    # SQLAlchemy Core를 사용한 효율적인 bulk update
    keywords_table = table('keywords', column('keyword'), column('frequency'))
    
    # 업데이트할 파라미터 리스트 생성
    update_params = [
        {'_keyword': kw, '_frequency': freq} for kw, freq in keyword_counts.items()
    ]
    
    # UPDATE 구문 정의
    update_stmt = (
        keywords_table.update()
        .where(keywords_table.c.keyword == text(':_keyword'))
        .values(frequency=text(':_frequency'))
    )

    try:
        with DB_ENGINE.connect() as connection:
            with connection.begin(): # 트랜잭션 시작
                connection.execute(update_stmt, update_params)
        print("✅ DB 업데이트 완료!")
    except Exception as e:
        print(f"❌ DB 업데이트 중 오류 발생: {e}")

    # 4. 결과 샘플 출력
    df_results = pd.DataFrame(list(keyword_counts.items()), columns=['keyword', 'frequency'])
    print("\n--- 빈도수 계산 결과 (상위 20개) ---")
    print(df_results.sort_values(by='frequency', ascending=False).head(20))


if __name__ == "__main__":
    main()