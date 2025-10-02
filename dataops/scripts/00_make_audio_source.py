# dataops/scripts/00_make_audio_source.py
"""
Hugging Face 'zeroth_korean' 데이터셋에서 레퍼런스 음원을 추출합니다.
추출된 음원은 5~10초 길이로 필터링 및 샘플링된 후, FLAC 형식으로 변환되어
MinIO 버킷(s3://asr-lake/audio_source/)에 업로드되고, 메타데이터는 PostgreSQL에 저장됩니다.

Usage:
    스크립트 실행 전, 프로젝트 루트에 .env 파일을 생성하고
    MINIO_ENDPOINT_URL, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, DATABASE_URL
    환경변수를 설정해야 합니다.

    # 프로젝트 루트(repo/)에서 실행
    python -m dataops.scripts.00_make_audio_source
"""

import os
import io
import pandas as pd
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv

# --- S3/DB 라이브러리 ---
import boto3
from sqlalchemy import create_engine, text

# --- Hugging Face 라이브러리 ---
from datasets import load_dataset, concatenate_datasets

# ======================================================================================
# --- ⚙️ 설정 (Configuration) ---
# ======================================================================================

# .env 파일에서 환경변수 로드
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env.dev"
load_dotenv(dotenv_path=dotenv_path)

# --- MinIO (S3) 설정 ---
MINIO_ENDPOINT_URL = os.getenv("MINIO_ENDPOINT_URL")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
S3_BUCKET_NAME = "asr-lake"
S3_AUDIO_SOURCE_PREFIX = "audio_source/"

# --- PostgreSQL 설정 ---
DATABASE_URL = os.getenv("DATABASE_URL")
TARGET_TABLE_NAME = "audio_source" # 데이터를 삽입할 테이블 이름

# --- 데이터 처리 파라미터 ---
MIN_UTTERANCES = 5   # 필터링할 화자별 최소 발화 수
MIN_DURATION_SEC = 5 # 필터링할 최소 음성 길이 (초)
MAX_DURATION_SEC = 10# 필터링할 최대 음성 길이 (초)
MAX_SAMPLES_PER_SPEAKER = 20 # 화자별 최대 샘플링 수

# ======================================================================================
# --- ☁️ S3 및 DB 클라이언트 초기화 ---
# ======================================================================================

def get_s3_client():
    """MinIO(S3) 클라이언트를 생성합니다."""
    return boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT_URL,
        aws_access_key_id=MINIO_ACCESS_KEY,
        aws_secret_access_key=MINIO_SECRET_KEY,
    )

def get_db_engine():
    """PostgreSQL DB 엔진을 생성합니다."""
    return create_engine(DATABASE_URL)


# ======================================================================================
# --- 🚀 메인 실행 함수 ---
# ======================================================================================

def process_and_upload_dataset():
    """데이터셋을 로드, 필터링, 샘플링하고 오디오를 MinIO에 업로드, 메타데이터는 DB에 저장합니다."""
    
    s3_client = get_s3_client()
    db_engine = get_db_engine()

    # 1. 데이터셋 로드 및 train/test 합치기
    print("💿 'kresnik/zeroth_korean' 데이터셋을 로드합니다...")
    dataset = load_dataset("kresnik/zeroth_korean", trust_remote_code=True)
    full_ds = concatenate_datasets([dataset['train'], dataset['test']])
    print(f"✅ 총 {len(full_ds)}개의 발화를 로드했습니다.")

    # 2. 발화 수가 5개 미만인 화자 제외 (메타데이터 우선 처리)
    print(f"\n🗑️ 발화 수가 {MIN_UTTERANCES}개 미만인 화자를 제외합니다...")
    df_meta = pd.DataFrame({'speaker_id': full_ds['speaker_id']})
    speaker_counts = df_meta['speaker_id'].value_counts()
    speakers_to_keep = set(speaker_counts[speaker_counts >= MIN_UTTERANCES].index)
    
    # 3. 길이가 5~10초인 음원만 필터링
    print(f"\n⌛ 길이가 {MIN_DURATION_SEC}~{MAX_DURATION_SEC}초 사이인 음원만 필터링합니다...")
    
    def is_valid(example):
        # 화자 목록과 길이를 동시에 필터링
        if example['speaker_id'] not in speakers_to_keep:
            return False
        
        audio_array = example['audio']['array']
        sampling_rate = example['audio']['sampling_rate']
        duration = len(audio_array) / sampling_rate
        return MIN_DURATION_SEC <= duration <= MAX_DURATION_SEC

    filtered_ds = full_ds.filter(is_valid, num_proc=os.cpu_count())
    print(f"✅ {len(filtered_ds)}개의 발화가 필터링 후 남았습니다.")

    # 4. 화자별 무작위 샘플링 (pandas를 이용한 효율적인 인덱싱)
    print(f"\n✂️ 각 화자별로 최대 {MAX_SAMPLES_PER_SPEAKER}개의 발화를 무작위 샘플링합니다...")
    df_filtered_meta = filtered_ds.to_pandas()
    df_sampled_meta = df_filtered_meta.groupby('speaker_id', group_keys=False).apply(
        lambda g: g.sample(n=min(len(g), MAX_SAMPLES_PER_SPEAKER), random_state=42)
    )
    
    # 최종 선택된 데이터의 인덱스를 사용하여 원본 Dataset에서 데이터를 선택
    final_ds = filtered_ds.select(df_sampled_meta.index)
    print(f"✅ 총 {len(final_ds)}개의 발화가 최종 선택되었습니다.")

    # 5. MinIO 업로드 및 DB에 저장할 데이터 준비
    print(f"\n☁️ 오디오를 FLAC으로 변환하여 MinIO에 업로드하고 DB에 저장할 데이터를 준비합니다...")
    
    records_to_insert = []
    for item in tqdm(final_ds, desc="Uploading to MinIO"):
        speaker_id = item['speaker_id']
        original_id = item['id']
        audio_data = item['audio']
        audio_array = audio_data['array']
        sampling_rate = audio_data['sampling_rate']
        
        # S3에 저장할 파일 이름(Key) 및 URI 생성
        s3_key = f"{S3_AUDIO_SOURCE_PREFIX}{speaker_id}-{original_id}.flac"
        s3_uri = f"s3://{S3_BUCKET_NAME}/{s3_key}"
        
        # 오디오 데이터를 FLAC 형식으로 메모리 내에서 변환
        buffer = io.BytesIO()
        sf.write(buffer, audio_array, sampling_rate, format='FLAC')
        buffer.seek(0) # 버퍼의 포인터를 처음으로 이동
        
        # MinIO에 업로드
        s3_client.upload_fileobj(buffer, S3_BUCKET_NAME, s3_key)
        
        # DB에 저장할 레코드 추가 (테이블 스키마에 맞춰 작성)
        records_to_insert.append({
            "speaker_id": speaker_id,
            "audio_uri": s3_uri,
            "duration_sec": len(audio_array) / sampling_rate,
            "sample_rate": sampling_rate,
            "transcript": item['text'],
            # gender, locale 등 필요한 다른 컬럼도 추가 가능
            # "gender": item.get('gender'), 
            # "locale": "ko-KR",
        })

    # 6. PostgreSQL에 데이터 일괄 삽입 (Bulk Insert)
    if not records_to_insert:
        print("\n⚠️ 업로드 및 저장할 데이터가 없습니다. 스크립트를 종료합니다.")
        return

    print(f"\n💾 {len(records_to_insert)}개의 레코드를 PostgreSQL '{TARGET_TABLE_NAME}' 테이블에 저장합니다...")
    df_to_insert = pd.DataFrame(records_to_insert)
    
    with db_engine.connect() as connection:
        # DataFrame을 사용하여 테이블에 효율적으로 데이터 삽입
        df_to_insert.to_sql(
            TARGET_TABLE_NAME, 
            con=connection, 
            if_exists='append', # 기존 테이블에 데이터 추가
            index=False,
            method='multi' # 여러 row를 한번에 insert하여 속도 향상
        )
    
    print(f"\n🎉 모든 작업 완료!")
    print("\n--- DB에 저장된 데이터 샘플 ---")
    print(df_to_insert.head())

# --- 스크립트 실행 ---
if __name__ == "__main__":
    process_and_upload_dataset()