## Dataset Export

```
python -m dataops.scripts.build_hf_dataset \
  --dataset-tag 20240915_v1 \
  --save-to-disk
```

## LoRA Training

```bash
set -a && source conf/.env.dev && set +a
accelerate launch -m training.train --config conf/training/whisper_lora.yaml
```

필요 시 `conf/training/whisper_lora.yaml`을 수정해 데이터셋 경로, 하이퍼파라미터, LoRA 설정 등을 조정한 뒤 실행하세요.

## Merge & Convert Model
```bash
python -m scripts.merge_whisper_lora \
  --base_model openai/whisper-large-v3-turbo \
  --lora_path runs/whisper_lora_20251022/checkpoint-29516 \
  --out_dir runs/whisper_lora_20251022/merged_whisper

python -m scripts.convert_to_faster_whisper \
  --hf_model_dir runs/whisper_lora_20251022/merged_whisper \
  --ct2_out_dir runs/whisper_lora_20251022/merged_whisper_ct2 \
  --quantization int8_float16 \
  --force
```

## Transcribe Long Audio
```bash
python -m scripts.transcribe_long_audio \
  --model_dir runs/whisper_lora_20251022/merged_whisper_ct2 \
  --audio /path/to/your/audio.wav \
  --device cuda \
  --compute_type float16 \
  --beam_size 5 \
  --temperature 0.0 \
  --vad \
  --txt transcribe/whisper_lora_20251022/transcript.txt \
  --srt transcribe/whisper_lora_20251022/transcript.srt
```
