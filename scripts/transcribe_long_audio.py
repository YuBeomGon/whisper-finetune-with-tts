#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CTranslate2(faster-whisper) 모델로 긴 오디오 전사

Usage:
  python -m scripts.transcribe_long_audio \
    --model_dir out/whisper-large-v3-turbo-ct2 \
    --audio /path/to/audio.wav \
    --device cuda --compute_type float16 \
    --language ko --beam_size 5 --temperature 0.0 --vad \
    --txt out/transcript.txt --srt out/transcript.srt
"""
import argparse
import math
import os
from datetime import datetime

from inference.runner import transcribe_long_audio
from inference.io_writers import write_srt_file, write_txt_file


def parse_args():
    p = argparse.ArgumentParser()
    # 필수
    p.add_argument("--model_dir", type=str, required=True, help="CT2 model directory")
    p.add_argument("--audio", type=str, required=True, help="오디오 파일 경로")
    # 런타임
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--compute_type", type=str, default="float16",
                   choices=["default", "int8", "int8_float16", "int16", "float16", "float32"])
    # ASR 옵션
    p.add_argument("--language", type=str, default="ko")
    p.add_argument("--task", type=str, default="transcribe", choices=["transcribe", "translate"])
    p.add_argument("--initial_prompt", type=str,
                   default="이 내용은 보험 상담 전화 통화입니다. 주요 보험 용어는 AIG 손해보험, 보험료, 보험금, 보장개시일, 면책기간, 약관, 특약 등입니다.")
    p.add_argument("--beam_size", type=int, default=10)
    p.add_argument("--best_of", type=int, default=10)
    p.add_argument("--patience", type=float, default=1.0)
    p.add_argument("--length_penalty", type=float, default=1.0)
    p.add_argument("--repetition_penalty", type=float, default=1.05)
    p.add_argument("--no_repeat_ngram_size", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--suppress_blank", dest="suppress_blank", action="store_true")
    p.add_argument("--no_suppress_blank", dest="suppress_blank", action="store_false")
    p.set_defaults(suppress_blank=True)
    p.add_argument("--compression_ratio_threshold", type=float, default=2.2)
    p.add_argument("--log_prob_threshold", type=float, default=-1.0)
    p.add_argument("--no_speech_threshold", type=float, default=0.6)
    p.add_argument("--condition_on_previous_text", dest="condition_on_previous_text", action="store_true")
    p.add_argument("--no_condition_on_previous_text", dest="condition_on_previous_text", action="store_false")
    p.set_defaults(condition_on_previous_text=True)
    p.add_argument("--word_timestamps", dest="word_timestamps", action="store_true")
    p.add_argument("--no_word_timestamps", dest="word_timestamps", action="store_false")
    p.set_defaults(word_timestamps=True)
    p.add_argument("--chunk_length", type=int, default=30)
    p.add_argument("--prepend_punctuations", type=str, default="\"'?¿([{-")
    p.add_argument("--append_punctuations", type=str, default="\"'.。,，!！?？:：\")]}、")
    # VAD
    p.add_argument("--vad", dest="vad", action="store_true")
    p.add_argument("--no_vad", dest="vad", action="store_false")
    p.set_defaults(vad=True)
    p.add_argument("--vad_threshold", type=float, default=0.5)
    p.add_argument("--min_speech_ms", type=int, default=400)
    p.add_argument("--max_speech_s", type=float, default=float("inf"))
    p.add_argument("--min_silence_ms", type=int, default=1000)
    p.add_argument("--speech_pad_ms", type=int, default=400)
    # 출력
    p.add_argument("--txt", type=str, default=None)
    p.add_argument("--srt", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    # VAD 옵션 구성
    vad_params = None
    if args.vad:
        vad_params = dict(
            threshold=float(args.vad_threshold),
            min_speech_duration_ms=int(args.min_speech_ms),
            min_silence_duration_ms=int(args.min_silence_ms),
            speech_pad_ms=int(args.speech_pad_ms),
        )
        if not math.isinf(args.max_speech_s):
            vad_params["max_speech_duration_s"] = float(args.max_speech_s)

    segments, info = transcribe_long_audio(
        model_dir=args.model_dir,
        audio=args.audio,
        device=args.device,
        compute_type=args.compute_type,
        language=(None if args.language in (None, "", "auto") else str(args.language)),
        task=str(args.task),
        initial_prompt=str(args.initial_prompt),
        beam_size=int(args.beam_size) if args.beam_size else None,
        best_of=int(args.best_of),
        patience=float(args.patience),
        length_penalty=float(args.length_penalty),
        repetition_penalty=float(args.repetition_penalty),
        no_repeat_ngram_size=int(args.no_repeat_ngram_size),
        temperature=float(args.temperature),
        suppress_blank=bool(args.suppress_blank),
        compression_ratio_threshold=float(args.compression_ratio_threshold),
        log_prob_threshold=float(args.log_prob_threshold),
        no_speech_threshold=float(args.no_speech_threshold),
        condition_on_previous_text=False,  # 실전 안정성
        word_timestamps=bool(args.word_timestamps),
        chunk_length=int(args.chunk_length),
        prepend_punctuations=args.prepend_punctuations,
        append_punctuations=args.append_punctuations,
        vad_filter=bool(args.vad),
        vad_parameters=vad_params,
    )

    print(f"[info] language={info.language}, prob={info.language_probability:.3f}, segments={len(segments)}")

    # prefix: 모델 경로에 'deepdml' 포함되면 deepdml, 아니면 tune
    prefix = "deepdml" if "deepdml" in str(args.model_dir).lower() else "tune"
    audio_basename = os.path.basename(args.audio)
    audio_stem = os.path.splitext(audio_basename)[0]
    stem = f"{prefix}_{audio_stem}"

    if args.txt:
        out_dir = os.path.dirname(args.txt) or "."
        os.makedirs(out_dir, exist_ok=True)
        write_txt_file(segments, os.path.join(out_dir, f"{stem}.txt"))
        print(f"[save] txt: {os.path.join(out_dir, f'{stem}.txt')}")

    if args.srt:
        out_dir = os.path.dirname(args.srt) or "."
        os.makedirs(out_dir, exist_ok=True)
        write_srt_file(segments, os.path.join(out_dir, f"{stem}.srt"))
        print(f"[save] srt: {os.path.join(out_dir, f'{stem}.srt')}")

    preview = "".join(s.text for s in segments[:5]).strip()
    print("[preview]", preview[:200])


if __name__ == "__main__":
    main()
