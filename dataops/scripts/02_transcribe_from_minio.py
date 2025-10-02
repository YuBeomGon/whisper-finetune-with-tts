# dataops/scripts/02_transcribe_from_minio.py
"""
MinIO 버킷에 있는 모든 원본 음성 파일을 faster-whisper를 사용하여 STT(음성인식)합니다.
결과는 data/processed/transcripts/ 폴더에 타임스탬프가 포함된 SRT 자막 파일로 저장됩니다.

Usage:
    # 프로젝트 루트(repo/)에서 실행
    # (GPU 메모리에 따라 model_size, compute_type, batch_size 조정 필요)
    python -m dataops.scripts.02_transcribe_from_minio
"""
import os
import io
from tqdm import tqdm
from dotenv import load_dotenv
import boto3
from faster_whisper import WhisperModel

# --- ⚙️ 설정 ---
# `conf/.env` 파일 경로를 정확히 지정
dotenv_path = os.path.join(os.path.dirname(__file__), '..', '..', 'conf', '.env.dev')
load_dotenv(dotenv_path=dotenv_path)


# MinIO 설정
MINIO_ENDPOINT_URL = os.getenv("MINIO_ENDPOINT_URL")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
S3_BUCKET_NAME = "ingest-raw-aig"  # 원본 음원이 있는 버킷

# Whisper 모델 설정
MODEL_SIZE = "deepdml/faster-whisper-large-v3-turbo-ct2"
COMPUTE_TYPE = "float16" # V100, A100 등 Tensor Core GPU 사용 시
DEVICE = "cuda"

# 출력 경로 설정
OUTPUT_DIR = "data/processed/transcripts"


# --- ▼▼▼ [추가] 타임스탬프 포맷 변환 헬퍼 함수 ▼▼▼ ---
def format_timestamp(seconds: float) -> str:
    """초 단위 시간을 SRT 형식(HH:MM:SS,ms)의 문자열로 변환합니다."""
    assert seconds >= 0, "음수 시간은 변환할 수 없습니다."
    milliseconds = round(seconds * 1000.0)

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    seconds = milliseconds // 1_000
    milliseconds %= 1_000

    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
# --- ▲▲▲ 여기까지 추가 ▲▲▲ ---


def transcribe_audio_from_minio():
    """MinIO 버킷의 오디오 파일을 STT하여 SRT 파일로 저장합니다."""
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    s3_client = boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT_URL,
        aws_access_key_id=MINIO_ACCESS_KEY,
        aws_secret_access_key=MINIO_SECRET_KEY,
    )
    
    print(f"Whisper 모델 '{MODEL_SIZE}' 로드 중...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("✅ 모델 로드 완료.")

    objects = s3_client.list_objects_v2(Bucket=S3_BUCKET_NAME)
    if 'Contents' not in objects:
        print(f"'{S3_BUCKET_NAME}' 버킷에 파일이 없습니다.")
        return

    audio_files = [obj['Key'] for obj in objects['Contents']]
    print(f"총 {len(audio_files)}개의 오디오 파일을 STT합니다.")

    for s3_key in tqdm(audio_files, desc="Transcribing audio"):
        try:
            response = s3_client.get_object(Bucket=S3_BUCKET_NAME, Key=s3_key)
            audio_bytes = response['Body'].read()
            audio_buffer = io.BytesIO(audio_bytes)
            
            # --- ▼▼▼ [수정] STT 수행 및 SRT 형식으로 결과 저장 ▼▼▼ ---
            # VAD 필터를 사용하면 음성이 없는 구간을 기준으로 문장을 더 잘 나눕니다.
            segments, info = model.transcribe(audio_buffer, beam_size=5, language="ko", vad_filter=True)
            
            srt_content = []
            # enumerate를 사용해 자막 번호를 1부터 매깁니다.
            for i, segment in enumerate(segments, 1):
                start_time = format_timestamp(segment.start)
                end_time = format_timestamp(segment.end)
                text = segment.text.strip()
                
                # SRT 블록 생성
                srt_block = f"{i}\n{start_time} --> {end_time}\n{text}\n"
                srt_content.append(srt_block)
            
            # 출력 파일 확장자를 .srt로 변경
            output_filename = os.path.splitext(os.path.basename(s3_key))[0] + ".srt"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(srt_content))
            # --- ▲▲▲ 여기까지 수정 ▲▲▲ ---

        except Exception as e:
            print(f"'{s3_key}' 처리 중 오류 발생: {e}")

    print("\n🎉 모든 STT 작업 완료!")


if __name__ == "__main__":
    transcribe_audio_from_minio()