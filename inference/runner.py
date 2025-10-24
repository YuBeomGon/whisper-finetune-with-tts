#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reusable runner functions for merging LoRA, converting to CT2, and transcribing audio.
"""
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Tuple, Optional, List

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel


# ---------- LoRA merge ----------

def _to_torch_dtype(name: str):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def merge_whisper_lora(
    *,
    base_model: str,
    lora_path: str,
    out_dir: str,
    dtype: str = "float16",
    device: str = "cuda",
    language: Optional[str] = None,
    task: str = "transcribe",
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    torch_dtype = _to_torch_dtype(dtype)
    torch_device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")

    print(f"[load] base: {base_model}")
    base = WhisperForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch_dtype, low_cpu_mem_usage=True
    ).to(torch_device)

    print(f"[attach] lora: {lora_path}")
    peft_model = PeftModel.from_pretrained(base, lora_path, is_trainable=False)

    print("[merge] merge_and_unload() ...")
    merged = peft_model.merge_and_unload()
    merged.to("cpu")

    print(f"[save] model → {out_dir}")
    merged.save_pretrained(out_dir, safe_serialization=True)

    print("[save] processor ...")
    proc = WhisperProcessor.from_pretrained(base_model, language=language, task=task)
    proc.save_pretrained(out_dir)
    print("[OK] merged model saved:", out_dir)


# ---------- HF → CTranslate2 ----------

_COPY_LIST = [
    "tokenizer.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
]


def convert_to_ct2(
    *,
    hf_model_dir: str,
    ct2_out_dir: str,
    quantization: str = "float16",
    force: bool = False,
) -> None:
    cli = shutil.which("ct2-transformers-converter")
    if cli is None:
        raise RuntimeError("ct2-transformers-converter not found. pip install ctranslate2")

    hf_dir = Path(hf_model_dir)
    out_dir = Path(ct2_out_dir)

    if out_dir.exists():
        if force:
            shutil.rmtree(out_dir)
        else:
            raise RuntimeError(f"Output dir exists: {out_dir} (use --force to overwrite)")

    cmd = [
        cli,
        "--model", str(hf_dir),
        "--output_dir", str(out_dir),
        "--quantization", quantization,
    ]
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in _COPY_LIST:
        src = hf_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    print("[copy]", " ".join(copied) if copied else "(no extra files to copy)")
    print("[OK] converted:", out_dir)


# ---------- CTranslate2 inference ----------

def transcribe_long_audio(
    *,
    model_dir: str,
    audio: str,
    device: str = "cuda",
    compute_type: str = "float16",
    language: Optional[str] = "ko",
    task: str = "transcribe",
    initial_prompt: Optional[str] = None,
    beam_size: Optional[int] = 10,
    best_of: int = 10,
    patience: float = 1.0,
    length_penalty: float = 1.0,
    repetition_penalty: float = 1.05,
    no_repeat_ngram_size: int = 5,
    temperature: float = 0.0,
    suppress_blank: bool = True,
    compression_ratio_threshold: float = 2.2,
    log_prob_threshold: float = -1.0,
    no_speech_threshold: float = 0.6,
    condition_on_previous_text: bool = False,
    word_timestamps: bool = True,
    chunk_length: int = 30,
    prepend_punctuations: str = "\"'?¿([{-",
    append_punctuations: str = "\"'.。,，!！?？:：\")]}、",
    vad_filter: bool = True,
    vad_parameters: Optional[dict] = None,
):
    from faster_whisper import WhisperModel  # lazy import

    print(f"[load] CT2 model: {model_dir}")
    model = WhisperModel(model_dir, device=device, compute_type=compute_type)

    print(f"[transcribe] {audio}")
    segments, info = model.transcribe(
        audio,
        task=task,
        language=language,
        initial_prompt=initial_prompt,
        beam_size=beam_size if beam_size else None,
        best_of=best_of,
        patience=patience,
        length_penalty=length_penalty,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        temperature=temperature,
        suppress_blank=suppress_blank,
        compression_ratio_threshold=compression_ratio_threshold,
        log_prob_threshold=log_prob_threshold,
        no_speech_threshold=no_speech_threshold,
        condition_on_previous_text=condition_on_previous_text,
        word_timestamps=word_timestamps,
        chunk_length=chunk_length,
        prepend_punctuations=prepend_punctuations,
        append_punctuations=append_punctuations,
        vad_filter=vad_filter,
        vad_parameters=vad_parameters,
    )

    return list(segments), info
