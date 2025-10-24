#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HF Whisper → CTranslate2(faster-whisper) 변환 스크립트

Usage:
  python -m scripts.convert_to_faster_whisper \
    --hf_model_dir out/whisper-large-v3-turbo-merged \
    --ct2_out_dir out/whisper-large-v3-turbo-ct2 \
    --quantization int8_float16 --force
"""
import argparse

from inference.runner import convert_to_ct2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hf_model_dir", type=str, required=True, help="Merged HF model dir")
    p.add_argument("--ct2_out_dir", type=str, required=True, help="Output CT2 dir")
    p.add_argument("--quantization", type=str, default="float16", choices=["float32", "float16", "int8", "int8_float16", "int16"])
    p.add_argument("--force", action="store_true", help="Overwrite if exists")
    return p.parse_args()


def main():
    args = parse_args()
    convert_to_ct2(
        hf_model_dir=args.hf_model_dir,
        ct2_out_dir=args.ct2_out_dir,
        quantization=args.quantization,
        force=args.force,
    )


if __name__ == "__main__":
    main()
