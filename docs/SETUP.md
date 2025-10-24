## 환경 준비 (SETUP)

### 요구 사항
- Python 3.10+
- CUDA 가능 GPU (권장) 및 NVIDIA 드라이버/CUDA 런타임
- ffmpeg, sox (오디오 유틸 권장)
- PostgreSQL, MinIO, vLLM 서버 접근 가능

### 설치
```bash
pip install -r requirements.txt
# (선택) 분산/가속 설정
accelerate config
```

### 환경변수(.env) 준비
- 위치 우선순위: `conf/.env.<APP_ENV>` → `tts-pipe/conf/.env.<APP_ENV>` → `conf/.env` → `tts-pipe/conf/.env`
- 기본 `APP_ENV=dev` 가정. 예시: `tts-pipe/conf/.env.dev`

필수 키
- DATABASE_URL: PostgreSQL 접속 문자열 (예: postgresql+psycopg2://user:pass@host:5432/db)
- MINIO_ENDPOINT_URL, MINIO_ACCESS_KEY, MINIO_SECRET_KEY

권장/옵션 키 (기본값 존재)
- MINIO_BUCKET_NAME (기본 asr-lake)
- MINIO_BUCKET_TRAIN (기본 MINIO_BUCKET_NAME)
- VLLM_API_URL (기본 http://127.0.0.1:27150/v1/chat/completions)
- VLLM_MODEL_NAME (기본 meta-llama/Llama-3.3-70B-Instruct)
- WHISPER_MODEL (기본 deepdml/faster-whisper-large-v3-turbo-ct2)
- OUTPUT_PREFIX (기본 aig), OUTPUT_TZ (기본 Asia/Seoul)
- CER_THRESHOLD (기본 0.10), BATCH (기본 256), USE_TMP_FILES(0/1)

예시(.env.dev)
```bash
DATABASE_URL=postgresql+psycopg2://USER:PASS@DB_HOST:5432/aig
MINIO_ENDPOINT_URL=http://127.0.0.1:9000
MINIO_ACCESS_KEY=minio
MINIO_SECRET_KEY=minio123
MINIO_BUCKET_NAME=asr-lake
MINIO_BUCKET_TRAIN=asr-lake

VLLM_API_URL=http://127.0.0.1:27150/v1/chat/completions
VLLM_MODEL_NAME=meta-llama/Llama-3.3-70B-Instruct
WHISPER_MODEL=deepdml/faster-whisper-large-v3-turbo-ct2

OUTPUT_PREFIX=aig
OUTPUT_TZ=Asia/Seoul
CER_THRESHOLD=0.10
BATCH=256
```

### 서비스 준비 체크리스트
- DB(PostgreSQL) 연결 확인: `psql` 혹은 `sqlalchemy`로 접속 테스트
- MinIO 접속/권한 확인: 버킷 존재 유무, 오브젝트 업/다운로드 권한
- vLLM API 기동 확인: OpenAI 호환 `/v1/chat/completions` 엔드포인트 응답

### 환경 로드 팁
```bash
set -a && source conf/.env.dev && set +a
python -c "import os;print(os.getenv('DATABASE_URL'))"
```


