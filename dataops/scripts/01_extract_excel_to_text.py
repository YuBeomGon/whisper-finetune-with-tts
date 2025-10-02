# dataops/scripts/01_extract_excel_to_text.py
"""
data/raw/ 폴더의 모든 엑셀 파일 텍스트를 추출합니다.
1. data/processed/official_scripts/ 폴더에 개별 텍스트 파일로 저장
2. PostgreSQL `utterances` 테이블에 내용 INSERT

Usage:
    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.01_extract_excel_to_text
"""
import pandas as pd
import os
import glob
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

# --- DB 라이브러리 추가 ---
from sqlalchemy import create_engine

# --- 경로 및 설정 ---
# .env 파일 경로 지정
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

# DB 접속 정보
DATABASE_URL = os.getenv("DATABASE_URL")
TARGET_TABLE_NAME = "documents"

# 파일 경로
RAW_DATA_DIR = "data/raw"
OUTPUT_DIR = "data/processed/official_scripts"

def extract_and_save_scripts():
    """엑셀 파일 텍스트를 추출하여 로컬 파일과 DB에 모두 저장합니다."""
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    excel_files = glob.glob(os.path.join(RAW_DATA_DIR, "*.xlsx"))
    
    if not excel_files:
        print(f"오류: '{RAW_DATA_DIR}' 폴더에 엑셀 파일이 없습니다.")
        return

    print(f"총 {len(excel_files)}개의 엑셀 파일을 처리합니다.")
    
    # --- ▼▼▼ DB에 저장할 데이터를 담을 리스트 ▼▼▼ ---
    records_to_insert = []

    for file_path in tqdm(excel_files, desc="Processing Excel files"):
        try:
            file_texts = []
            xls = pd.ExcelFile(file_path)
            
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name, header=None)
                for row in df.itertuples():
                    for cell in row[1:]:
                        if pd.notna(cell) and str(cell).strip():
                            file_texts.append(str(cell))
            
            full_content = "\n".join(file_texts)
            base_filename = os.path.basename(file_path)

            # --- 1. 로컬 파일로 저장 ---
            output_filename = os.path.splitext(base_filename)[0] + ".txt"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_content)

            # --- 2. DB에 저장할 레코드 준비 ---
            records_to_insert.append({
                "source_file": base_filename,
                "source_type": "official_script",
                "content": full_content,
            })

        except Exception as e:
            print(f"'{file_path}' 처리 중 오류 발생: {e}")

    # --- ▼▼▼ 3. 모든 파일 처리 후 DB에 일괄 삽입 ▼▼▼ ---
    if not records_to_insert:
        print("\nDB에 저장할 데이터가 없습니다.")
        return
        
    try:
        print(f"\n💾 {len(records_to_insert)}개의 레코드를 PostgreSQL '{TARGET_TABLE_NAME}' 테이블에 저장합니다...")
        db_engine = create_engine(DATABASE_URL)
        df_to_insert = pd.DataFrame(records_to_insert)
        
        with db_engine.connect() as connection:
            df_to_insert.to_sql(
                TARGET_TABLE_NAME, 
                con=connection, 
                if_exists='append', 
                index=False,
                method='multi'
            )
        print("✅ DB 저장 완료!")
    except Exception as e:
        print(f"\nDB 저장 중 오류 발생: {e}")


if __name__ == "__main__":
    extract_and_save_scripts()