## Dataset Export

```
python -m dataops.scripts.build_hf_dataset \
  --dataset-tag 20240915_v1 \
  --save-to-disk
```

## LoRA Training

```
accelerate launch \
  -m training.train \
  --config conf/training/whisper_lora.yaml
```

필요 시 `conf/training/whisper_lora.yaml`을 수정해 데이터셋 경로, 하이퍼파라미터, LoRA 설정 등을 조정한 뒤 실행하세요.
