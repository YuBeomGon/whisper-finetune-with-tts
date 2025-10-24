# AIG Synthetic STT → Whisper Fine-Tuning Pipeline

이 프로젝트는 **두 단계**로 나뉘어 있습니다.

1. **Synthetic STT 데이터 준비 (TTS 파이프라인)**  
   └ 텍스트 생성 → CosyVoice TTS 합성 → Whisper 품질 검사 → 타임스탬프 정렬 → `train_utterances` 적재
2. **Whisper Fine-Tuning (STT 파이프라인)**  
   └ `train_utterances` 기반 Dataset 생성 → Whisper Large-v3 Turbo LoRA 학습 → 모델 배포

---

## 0. 공통 설정

```bash
pip install -r requirements.txt
set -a
source conf/.env.dev    # DATABASE_URL, MINIO_* 값 포함
set +a
```

- 환경 변수는 `dataops/config/settings.py`의 `Settings` 클래스에서 요구하는 값(DATABASE_URL, MINIO_ENDPOINT_URL 등)을 모두 채워야 합니다.
- Prefect/Accelerate 등을 사용하므로 `accelerate config`로 로컬 설정도 준비해 주세요.

---

## 1. Synthetic STT 데이터 준비 (Phase A)

### 1.1 전체 플로우 (요약)

| 단계 | 설명 | 주요 스크립트/플로우 |
|------|------|-----------------------|
| ① 참고 음성 추출 | Zeroth-Korean에서 화자당 5~10초 레퍼런스 추출 → MinIO 업로드 | `dataops/scripts/00_make_audio_source.py` |
| ② 텍스트 생성 | vLLM으로 키워드/문맥/교정 문장 생성 후 검증 | `dataops/scripts/20_gen_text_via_vllm.py`, `21_generate_contextual_text.py`, `22_verify_generated_text.py`<br>Prefect: `dataops/dag/text_pipeline_flow.py`, `dataops/flows/text/*` |
| ③ TTS 합성 | CosyVoice2 zero-shot으로 문장당 다수 화자 음성 생성 | `dataops/dag/audio_processing_flow.py`, `dataops/flows/audio/audio_processing_flow.py` |
| ④ Whisper QC | faster-whisper로 합성 음성 vs. 원문 CER 필터링 (`cer ≤ threshold`) | `tts-PoC/tts-data/scripts/prepare_hf_from_tts.py`, etc. |
| ⑤ 저장 | 모든 정보는 `train_utterances` 테이블에 모입니다. (audio_uri, original_text, normalized_text, cer …) |

텍스트 생성/검증/TTS 합성 단계는 Prefect 플로우(`dataops/dag/*`, `dataops/flows/*`) 또는 개별 스크립트로 실행할 수 있습니다.

### 1.2 타임스탬프 정렬 (`align_whisper_timestamps`)

`train_utterances.stt_result_aligned` 컬럼에는 `<|start|>원문<|end|>` 형식의 타임스탬프 라벨이 저장됩니다. 더 정확한 타이밍이 필요하다면 아래 스크립트를 이용해 Whisper Large-v3 Turbo로 다시 추론합니다.

```bash
accelerate launch --mixed_precision bf16 --num_processes 4 \
  -m dataops.scripts.align_whisper_timestamps \
  --sample-size 10000 \
  --cer-threshold 0.10
```

주요 옵션
- `--sample-size`: 처리할 샘플 수 (랜덤 추출, 기본 10,000)
- `--cer-threshold`: `train_utterances.cer`가 이 이하인 항목만 선택
- `--include-existing`: 이미 `stt_result_aligned`가 채워진 행도 재처리
- `--dry-run`: DB 업데이트 없이 결과만 로그

출력 예
```
<|0.00|>갑상선암은 초기에 발견하면 완치율이 매우 높습니다.<|5.12|><|5.88|>저희 AIG 보험사에서는...<|15.34|>
```

여러 `<|start|>문장<|end|>` 토큰이 하나의 문자열로 이어질 수 있습니다. Whisper fine-tuning 시 이 정보를 그대로 사용합니다.

---

## 2. Whisper Fine-Tuning (Phase B)

### 2.1 HF Dataset 생성 (`build_hf_dataset`)

```bash
python -m dataops.scripts.31_build_hf_dataset --dataset-tag 20251022_v1 --output-dir data/processed/datasets/20251022_v1 --config dataops/config/pipelines/dataset_export.yaml  --cer-threshold 0.08 --no-require-approved --save-to-disk
```

- `dataops/config/pipelines/dataset_export.yaml`에서 CER, 길이, 승인 여부 필터를 조정할 수 있습니다.
- 결과: `data/processed/datasets/<tag>/manifest.jsonl` + `DatasetDict(train/validation/test)`

**Dataset 필드 구성**

| 필드 | 설명 |
|------|------|
| `dataset_tag` | 실행 식별자 |
| `source_table` / `source_id` | 원본 텍스트 출처 테이블과 ID |
| `audio_uri` | MinIO 또는 로컬 오디오 경로 |
| `text` | 학습에 사용할 원문 문장(숫자·영문·기호 그대로 유지). |
| `original_text`, `normalized_text` | 참고용 (normalized_text는 TTS용 한글화 버전). |
| `stt_result_aligned` | Whisper Large-v3 Turbo로 추론한 타임 토큰 포함 라벨. |
| `cer`, `duration_sec`, `sample_rate`, `speaker_id`, `batch`, `verification_status` | 메타데이터 |

타임스탬프 라벨 예시:

```
<|0.00|>대리인 지정을 원하시면 고객님의 동의하에 신뢰할 수 있는 분을 선택하실 수 있습니다.<|6.72|>
<|0.00|>고객님의 개인정보 제공에 대한 보미를 거부하실 권리가 있으며<|4.26|><|4.26|>이에 따른 서비스 제한 사항에 대해 자세히 안내해 드릴 수 있습니다.<|8.54|>
```

※ `prepare_records()`에서 `original_text → text`로 rename 했으므로 downstream 코드는 `batch["text"]`만 사용하면 됩니다. 숫자/영문 표기가 보존된다는 점을 전제로 라벨 규칙이 적용됩니다.

#### 라벨 생성 규칙 (timestamps vs no-timestamps)

각 샘플은 다음 조건에 따라 두 가지 라벨 모드 중 하나로 학습에 사용됩니다.

- **timestamps 모드**
  - 조건: `stt_result_aligned`에 타임 토큰 쌍이 **정확히 1개** 있으며 그 쌍이 문장 앞/뒤에만 위치
  - 라벨: `prompt(no_timestamps=False)` + `<|t_start|>` + `text` + `<|t_end|>` + `<|eot|>`
  - 시간 토큰은 0.02 s 간격으로 양자화돼 토크나이즈됩니다.

- **no-timestamps 모드**
  - 조건: 위 조건을 만족하지 않는 모든 경우(중간 삽입, 다구간, 파싱 실패 등)
  - 라벨: `prompt(no_timestamps=True)` + `text` + `<|eot|>`

추가 참고
- `text`는 항상 원문 필드를 사용합니다 (숫자/영문 보존).
- timestamps 모드에서도 텍스트는 원문 그대로 사용합니다.
- 시간 토큰이 음수, 역전(`end <= start`), 30초 초과 등 이상치일 경우 자동으로 no-timestamps 폴백됩니다.

#### Augmentation 정책

학습 시 두 단계 증강이 적용됩니다. 관련 구현은 `training/augment.py`에서 관리합니다.

1. **Time-stretch (waveform)**
   - 적용 확률: 기본 `p=0.2`
   - 속도 범위: `rate ∈ [1.10, 1.35]` (빠르게만)
   - 라벨 모드: timestamps/no-timestamps 모두 허용
   - 처리 순서: 오디오 로드 → time-stretch → 16 kHz mono → 30 s pad_or_trim → 멜 스펙트로그램

2. **SpecAugment (mel)**
   - 항상 적용
   - 파라미터 (기본값):
     - `time_mask_param=40`, `num_time_masks=2`
     - `freq_mask_param=15`, `num_freq_masks=2`
   - time-mask는 활성(비패딩) 구간 내에서만 샘플링하여 무음 패딩에 마스킹이 걸리지 않도록 합니다.

### 2.2 Whisper LoRA 학습 (`training/train.py`)

1. `conf/training/whisper_lora.yaml`을 원하는 값으로 수정합니다.
2. 학습 실행

   ```bash
   accelerate launch \
     -m training.train \
     --config conf/training/whisper_lora.yaml
   ```

학습 시 주의사항
- LoRA는 디코더 self/cross attention(Q/K/V/Out)과 선택한 LayerNorm만 학습합니다. 나머지는 모두 freeze.
- 입력 데이터는 실행 중 MinIO에서 직접 읽어 멜 스펙트로그램을 생성 (`training/audio_utils.AudioFeatureExtractor`)
- `train.py`가 학습 가능한 파라미터 수를 로그로 출력합니다. (0이면 즉시 에러)

### 2.3 후속 작업

- `scripts/merge_whisper_lora.py`: HF Whisper + PEFT LoRA → 순정 HF 모델로 병합.
  ```bash
  python -m scripts.merge_whisper_lora \
    --base_model openai/whisper-large-v3-turbo \
    --lora_path runs/whisper_lora_20251022/checkpoint-29516 \
    --out_dir out/whisper-large-v3-turbo-merged \
    --dtype float16 --device cuda
  ```
- `scripts/convert_to_faster_whisper.py`: HF Whisper 모델을 CTranslate2(faster-whisper) 포맷으로 변환.
  ```bash
  python -m scripts.convert_to_faster_whisper \
    --hf_model_dir out/whisper-large-v3-turbo-merged \
    --ct2_out_dir out/whisper-large-v3-turbo-ct2 \
    --quantization int8_float16 --force
  ```
- `scripts/transcribe_long_audio.py`: CTranslate2(faster-whisper) 모델로 긴 오디오 전사.
  ```bash
  python -m scripts.transcribe_long_audio \
    --model_dir out/whisper-large-v3-turbo-ct2 \
    --audio /path/to/audio.wav \
    --device cuda --compute_type float16 \
    --language ko --beam_size 5 --temperature 0.0 --vad \
    --txt out/transcript.txt --srt out/transcript.srt
  ```

---

## 3. 디렉터리 구조 참고

```
tts-pipe/
├─ conf/                      # .env.*, training YAML
├─ dataops/
│  ├─ scripts/                # 개별 실행 스크립트
│  ├─ dag/                    # Prefect @flow 정의 (레거시)
│  └─ flows/                  # config-driven Prefect wrapper
├─ training/                  # LoRA 학습/유틸
├─ services/                  # vLLM 실행 관련 (예: docker-compose)
├─ data/processed/datasets/   # build_hf_dataset 출력 (save_to_disk)
└─ runs/                      # LoRA 학습 결과 (output_dir)
│
├─ scripts/                   # 모델 배포/변환/추론 유틸
├─ inference/                 # 추론 파이프라인 (추가 공통 유틸)

```

---

## 4. Troubleshooting

- **MinIO 누락 오디오**: `align_whisper_timestamps` 또는 학습 중 경고가 나오면 해당 샘플이 스킵됩니다. 필요 시 `train_utterances`에서 정리 후 재실행하세요.
- **NumPy 2.x 호환성**: 일부 라이브러리가 NumPy 2.x 를 아직 지원하지 않을 수 있습니다. `pip install "numpy<2"` 또는 scipy/sklearn 재설치를 권장합니다.
- **Accelerate import 에러**: `accelerate launch -m training.train` 실행 전 `PYTHONPATH=$(pwd)` 를 export 하면 패키지 탐색 문제를 줄일 수 있습니다.
- **LoRA 파라미터가 0으로 잡히는 경우**: LoRA target module 이름이 맞는지 (`add_lora_to_decoder_self_attn`) 체크하거나, base 모델이 변형되었는지 확인하세요.

---

## 5. 마무리

1. **Phase A** – 텍스트 생성 → CosyVoice TTS → Whisper CER/QC → `train_utterances` → `align_whisper_timestamps`  
2. **Phase B** – `build_hf_dataset` → HF Dataset & manifest → `training.train`으로 LoRA fine-tuning → 모델 병합/배포

필요에 따라 Prefect 플로우(`dataops/flows/*`)를 통째로 돌리거나, 각 스크립트를 개별 실행해도 됩니다. 설정 파일(`conf/training/*.yaml`, `dataops/config/pipelines/dataset_export.yaml`)을 조정해 원하는 데이터/학습 구성을 만들고, README를 최신 상태로 유지해 주세요.
