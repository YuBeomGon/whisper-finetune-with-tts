#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LoRA 병합 스크립트 (HF Whisper + PEFT LoRA → 순정 HF 모델 저장)

Usage:
  python -m scripts.merge_whisper_lora \
    --base_model openai/whisper-large-v3-turbo \
    --lora_path runs/whisper_lora_20251022/checkpoint-29516 \
    --out_dir out/whisper-large-v3-turbo-merged \
    --dtype float16 --device cuda
"""
import argparse

from inference.runner import merge_whisper_lora


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, required=True, help="HF model id or local path")
    p.add_argument("--lora_path", type=str, required=True, help="PEFT adapter dir (checkpoint)")
    p.add_argument("--out_dir", type=str, required=True, help="Where to save merged HF model")
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--language", type=str, default=None, help="Optional: processor default language")
    p.add_argument("--task", type=str, default="transcribe", help="processor default task")
    return p.parse_args()


def main():
    args = parse_args()
    merge_whisper_lora(
        base_model=args.base_model,
        lora_path=args.lora_path,
        out_dir=args.out_dir,
        dtype=args.dtype,
        device=args.device,
        language=args.language,
        task=args.task,
    )


if __name__ == "__main__":
    main()
