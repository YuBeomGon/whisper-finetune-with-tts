## COMMANDS (Copy & Paste)

사전 준비
```bash
set -a && source conf/.env.dev && set +a
```

### vLLM 서버 기동
```bash
bash services/vllm/run_vllm_llama3_70b.sh
# 또는 (Qwen)
bash services/vllm/run_vllm_qwen_72b.sh
```

### 텍스트 파이프라인 (생성/검증)
```bash
python -m dataops.flows.text.text_pipeline_flow

# 개별 실행
python -m dataops.flows.text.keyword_text_generation_flow
python -m dataops.flows.text.contextual_text_generation_flow
python -m dataops.flows.text.correction_text_generation_flow
python -m dataops.flows.text.text_verification_flow
```

### 오디오 파이프라인 워커 (GPU 병렬)
```bash
# <PROCS_PER_GPU>: GPU당 프로세스 수 (예: 1)
GPUS="0 1 2 3" BATCH=256 ./dataops/workers/run_tts_workers.sh 1
```

### 원본 음원 소스 만들기 (Zeroth-Korean → MinIO/DB)
```bash
python -m dataops.scripts.00_make_audio_source
```

### 공식 스크립트 추출 (XLSX → txt/DB)
```bash
python -m dataops.scripts.01_extract_excel_to_text
```

### MinIO 음원 STT (faster-whisper, SRT 출력)
```bash
python -m dataops.scripts.02_transcribe_from_minio
```

### 스타일 예시 시드 주입
```bash
python -m dataops.scripts.03_seed_style_examples
```

### 키워드 추출 및 빈도 계산
```bash
python -m dataops.scripts.10_extract_golden_keywords
python -m dataops.scripts.11_count_keywords_frequency
```

### 전사(SRT) 파싱 → DB 저장
```bash
python -m dataops.scripts.12_parse_and_store_transcripts
```

### 수작업 오류 사전 구축 → 평가 카운트
```bash
python -m dataops.scripts.13_build_error_types
python -m dataops.scripts.14_run_evaluation --model-version deepdml/faster-whisper-large-v3-turbo-ct2
```

### 타임스탬프 정렬 (Whisper Turbo)
```bash
accelerate launch --mixed_precision bf16 --num_processes 4 \
  -m dataops.scripts.30_align_whisper_timestamps \
  --sample-size 10000 --cer-threshold 0.10
```

### HF Dataset Export
```bash
python -m dataops.scripts.31_build_hf_dataset \
  --dataset-tag 20251022_v1 \
  --output-dir data/processed/datasets/20251022_v1 \
  --config dataops/config/pipelines/dataset_export.yaml \
  --cer-threshold 0.08 --no-require-approved --save-to-disk
```

### 학습 (LoRA)
```bash
accelerate launch -m training.train --config conf/training/whisper_lora.yaml
```

### LoRA 병합 → HF 모델
```bash
python -m scripts.merge_whisper_lora \
  --base_model openai/whisper-large-v3-turbo \
  --lora_path runs/whisper_lora_20251022/checkpoint-29516 \
  --out_dir runs/whisper_lora_20251022/merged_whisper \
  --dtype float16 --device cuda
```

### CTranslate2 변환 (faster-whisper)
```bash
python -m scripts.convert_to_faster_whisper \
  --hf_model_dir runs/whisper_lora_20251022/merged_whisper \
  --ct2_out_dir runs/whisper_lora_20251022/merged_whisper_ct2 \
  --quantization int8_float16 --force
```

### 긴 오디오 전사
### Policy Sentences (one-off)
```bash
# 스키마 생성 (예시)
psql -h localhost -p 27100 -U postgres -d postgres -f schema/019_create_policy_sentences.sql

# 드라이런 (일부 파일/라인만): LLM 호출, DB 미삽입
python -m dataops.scripts.23_build_policy_sentences --limit-files 1 --max-lines 200 --dry-run

# 실제 삽입 (배치 크기 조절)
python -m dataops.scripts.23_build_policy_sentences --batch-size 500
```
```bash
python -m scripts.transcribe_long_audio \
  --model_dir runs/whisper_lora_20251022/merged_whisper_ct2 \
  --audio /path/to/audio.wav \
  --device cuda --compute_type float16 \
  --language ko --beam_size 5 --temperature 0.0 --vad \
  --txt transcribe/whisper_lora_20251022/transcript.txt \
  --srt transcribe/whisper_lora_20251022/transcript.srt
```


