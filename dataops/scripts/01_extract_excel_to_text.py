import pandas as pd
import os
import glob
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text # 'text' 추가

# --- 경로 및 설정 (동일) ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

DATABASE_URL = os.getenv("DATABASE_URL")
TARGET_TABLE_NAME = "documents"

RAW_DATA_DIR = "data/raw"
OUTPUT_DIR = "data/processed/official_scripts"

def get_existing_files_from_db(engine):
    """DB의 'documents' 테이블에서 이미 처리된 'source_file' 목록을 가져옵니다."""
    existing_files = set()
    try:
        with engine.connect() as connection:
            # 테이블이 존재하지 않을 경우를 대비
            if not engine.dialect.has_table(connection, TARGET_TABLE_NAME):
                print(f"'{TARGET_TABLE_NAME}' 테이블이 존재하지 않아, 모든 파일을 새로 처리합니다.")
                return existing_files
                
            result = connection.execute(text(f"SELECT DISTINCT source_file FROM {TARGET_TABLE_NAME}"))
            for row in result:
                existing_files.add(row[0])
    except Exception as e:
        print(f"DB에서 기존 파일 목록 조회 중 오류 발생: {e}")
        # 오류 발생 시 안전하게 빈 목록 반환 (모든 파일을 다시 처리하게 될 수 있음)
    return existing_files

def extract_and_save_scripts():
    """엑셀 파일 텍스트를 추출하여 로컬 파일과 DB에 모두 저장합니다.
       (중복 파일 제외 로직 추가)
    """
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_excel_files = glob.glob(os.path.join(RAW_DATA_DIR, "*.xlsx"))
    
    if not all_excel_files:
        print(f"오류: '{RAW_DATA_DIR}' 폴더에 엑셀 파일이 없습니다.")
        return

    # --- ▼▼▼ 1. DB에 연결하고 이미 처리된 파일 목록 조회 ▼▼▼ ---
    try:
        db_engine = create_engine(DATABASE_URL)
        processed_files = get_existing_files_from_db(db_engine)
        print(f"DB에서 {len(processed_files)}개의 기처리 파일 목록을 확인했습니다.")
    except Exception as e:
        print(f"DB 연결 실패. 스크립트를 중단합니다. 오류: {e}")
        return

    # --- ▼▼▼ 2. 전체 파일 목록에서 기처리 파일 제외 ▼▼▼ ---
    files_to_process = []
    for f_path in all_excel_files:
        base_filename = os.path.basename(f_path)
        if base_filename not in processed_files:
            files_to_process.append(f_path)
        
    if not files_to_process:
        print(f"처리할 새로운 엑셀 파일이 없습니다. (총 {len(all_excel_files)}개 파일)")
        return

    print(f"총 {len(all_excel_files)}개 중 {len(files_to_process)}개의 신규 엑셀 파일을 처리합니다.")
    
    records_to_insert = []

    for file_path in tqdm(files_to_process, desc="Processing new Excel files"):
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
        print(f"\n💾 {len(records_to_insert)}개의 신규 레코드를 PostgreSQL '{TARGET_TABLE_NAME}' 테이블에 저장합니다...")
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