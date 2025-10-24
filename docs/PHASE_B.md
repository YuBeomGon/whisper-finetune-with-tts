## Phase B: 학습 (Dataset Export → LoRA → 병합/변환 → 전사)

### 1) Dataset Export
- 스크립트: `dataops/scripts/31_build_hf_dataset.py`
- 입력: `train_utterances` × 소스 테이블 조인 (generated/contextual/corrected)
- 필터: CER, 길이, 승인여부 등 (`dataops/config/pipelines/dataset_export.yaml`)
- 산출: `manifest.jsonl` + `DatasetDict(train/val/test)` (선택 저장)

예시
```bash
python -m dataops.scripts.31_build_hf_dataset \
  --dataset-tag 20251022_v1 \
  --output-dir data/processed/datasets/20251022_v1 \
  --config dataops/config/pipelines/dataset_export.yaml \
  --cer-threshold 0.08 --no-require-approved --save-to-disk
```

### 2) LoRA 학습
- 설정: `conf/training/whisper_lora.yaml`
- 실행
```bash
accelerate launch -m training.train --config conf/training/whisper_lora.yaml
```

### 2.1 라벨 생성 규칙 (timestamps vs no-timestamps)
- timestamps 모드
  - 조건: `stt_result_aligned`에 타임 토큰 쌍이 정확히 1개이며 문장 앞/뒤에만 위치
  - 라벨: `prompt(no_timestamps=False)` + `<|t_start|>` + `text` + `<|t_end|>` + `<|eot|>`
  - 시간 토큰은 0.02 s 간격으로 양자화되어 토크나이즈
- no-timestamps 모드
  - 조건: 위 조건 불충족(중간 삽입, 다구간, 파싱 실패 등)
  - 라벨: `prompt(no_timestamps=True)` + `text` + `<|eot|>`
- 공통
  - `text`는 원문(숫자/영문 보존) 사용
  - 이상치(음수, 역전 end<=start, 30초 초과 등)는 자동 no-timestamps 폴백

### 2.2 Augmentation 정책
1) Time-stretch (waveform)
- p=0.2, 속도: 1.10~1.35(가속)
- timestamps/no-timestamps 모두 허용
- 순서: 로드 → time-stretch → 16k mono → 30s pad_or_trim → mel

2) SpecAugment (mel)
- 항상 적용
- time_mask_param=40, num_time_masks=2
- freq_mask_param=15, num_freq_masks=2
- 무음 패딩이 아닌 활성 구간 내에서만 마스킹

### 3) 모델 병합/변환
- LoRA → HF 병합: `scripts/merge_whisper_lora.py`
- HF → CTranslate2 변환: `scripts/convert_to_faster_whisper.py`

### 4) 전사 테스트
```bash
python -m scripts.transcribe_long_audio \
  --model_dir runs/whisper_lora_20251022/merged_whisper_ct2 \
  --audio /path/to/audio.wav \
  --device cuda --compute_type float16 --language ko --beam_size 5 --vad \
  --txt transcribe/whisper_lora_20251022/transcript.txt \
  --srt transcribe/whisper_lora_20251022/transcript.srt
```


