## Phase A: 데이터 준비 (생성 → 합성 → QC → 적재)

### 1) 텍스트 준비
- 공식 스크립트 적재: `python -m dataops.scripts.01_extract_excel_to_text`
- 키워드 추출/빈도: `10_extract_golden_keywords`, `11_count_keywords_frequency`
- 스타일 시드: `03_seed_style_examples`
- 약관 라인 보강(텍스트 전용): `23_build_policy_sentences` (LLM 분절 + pron_text)

### 2) 텍스트 생성 (vLLM)
- 키워드/문맥/교정: `python -m dataops.flows.text.text_pipeline_flow`
- 품질 필터: 한글/구두점만 허용(pron_text), 중국어/일본어 배제, 검증(APPROVED)

### 3) 합성(TTS) → STT → QC(CER)
- 워커 실행: `./dataops/workers/run_tts_workers.sh 1` (GPU당 프로세스 수 지정)
- 동작: CosyVoice2 zero-shot 합성 → faster-whisper STT → CER<=임계치 통과 시 S3 업로드 및 `train_utterances` 적재
- 상태 전이: pending_tts → processing_tts → completed/failed_*

### 4) 전사/타임스탬프
- 원본 오디오 전사(SRT): `02_transcribe_from_minio`
- SRT 파싱→DB: `12_parse_and_store_transcripts`
- STT 오류 사전/평가: `13_build_error_types`, `14_run_evaluation`
- Whisper Turbo 재정렬: `30_align_whisper_timestamps`

### 산출물
- MinIO: 합성 오디오(`s3://<MINIO_BUCKET_TRAIN>/<OUTPUT_PREFIX>/...`)
- DB: generated/contextual/corrected_texts, transcript_segments, stt_error_types, train_utterances


