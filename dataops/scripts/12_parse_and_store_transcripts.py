# dataops/scripts/12_parse_and_store_transcripts.py
"""
`data/processed/transcripts/` 폴더의 모든 .srt 파일을 파싱하여,
각 세그먼트(자막 블록)를 `transcript_segments` DB 테이블에 저장합니다.

- 타임스탬프는 초(second) 단위 숫자로 변환됩니다.
- 이미 저장된 데이터는 중복으로 추가되지 않습니다.

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.12_parse_and_store_transcripts
"""
import os
import re
import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from datetime import timedelta

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

DATABASE_URL = os.getenv("DATABASE_URL")
DB_ENGINE = create_engine(DATABASE_URL)

TRANSCRIPTS_DIR = Path("./data/processed/transcripts")
TARGET_TABLE_NAME = "transcript_segments"
# 전사에 사용된 모델 정보를 여기에 하드코딩하거나 .env에서 가져옵니다.
MODEL_VERSION = "deepdml/faster-whisper-large-v3-turbo-ct2"

# --- 헬퍼 함수 ---

def srt_time_to_seconds(time_str: str) -> float:
    """SRT 타임스탬프('HH:MM:SS,ms')를 초 단위 float으로 변환합니다."""
    h, m, s_ms = time_str.replace(',', '.').split(':')
    s = float(s_ms)
    td = timedelta(hours=int(h), minutes=int(m), seconds=s)
    return td.total_seconds()

def parse_srt_file(file_path: Path) -> list:
    """ .srt 파일을 파싱하여 세그먼트 정보가 담긴 딕셔너리 리스트를 반환합니다. """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 정규표현식을 사용하여 SRT 블록을 한 번에 파싱 (더 안정적)
    pattern = re.compile(
        r'\d+\n'  # 자막 번호
        r'(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\n'  # 타임스탬프
        r'([\s\S]*?)\n\n',  # 텍스트 내용 (여러 줄 가능)
        re.UNICODE
    )
    
    segments = []
    for match in pattern.finditer(content):
        start_str, end_str, text_content = match.groups()
        segments.append({
            "start_sec": srt_time_to_seconds(start_str),
            "end_sec": srt_time_to_seconds(end_str),
            "content": text_content.strip()
        })
    return segments

# --- 🚀 메인 실행 로직 ---

def main():
    srt_files = list(TRANSCRIPTS_DIR.glob("*.srt"))
    if not srt_files:
        print(f"❌ 오류: '{TRANSCRIPTS_DIR}' 폴더에 .srt 파일이 없습니다.")
        return

    print(f"INFO: 총 {len(srt_files)}개의 전사 파일을 DB에 저장합니다.")
    
    all_segments = []
    for file_path in tqdm(srt_files, desc="Parsing SRT files"):
        source_file_name = file_path.stem  # .srt 확장자 제외
        segments = parse_srt_file(file_path)
        
        for seg in segments:
            seg['source_file'] = source_file_name
            seg['model_version'] = MODEL_VERSION
            all_segments.append(seg)

    if not all_segments:
        print("INFO: 파싱된 세그먼트가 없습니다.")
        return
        
    print(f"\n💾 {len(all_segments)}개의 세그먼트를 DB에 저장합니다...")
    df_to_insert = pd.DataFrame(all_segments)
    
    try:
        with DB_ENGINE.connect() as connection:
            with connection.begin():
                df_to_insert.to_sql('temp_segments', con=connection, if_exists='replace', index=False)
                # UNIQUE 제약조건(source_file, start_sec)에 따라 중복 데이터는 무시
                upsert_sql = text(f"""
                    INSERT INTO {TARGET_TABLE_NAME} (source_file, start_sec, end_sec, content, model_version)
                    SELECT source_file, start_sec, end_sec, content, model_version
                    FROM temp_segments
                    ON CONFLICT (source_file, start_sec) DO NOTHING;
                """)
                result = connection.execute(upsert_sql)
            print(f"✅ DB 저장 완료! {result.rowcount}개의 새로운 세그먼트가 추가되었습니다.")
    except Exception as e:
        print(f"❌ DB 저장 중 오류 발생: {e}")

if __name__ == "__main__":
    main()