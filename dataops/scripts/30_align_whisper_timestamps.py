#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Align train_utterances timestamps using Whisper Large-v3 Turbo (store decoded with timestamps as-is)."""

from __future__ import annotations

import argparse
import random
import re
import logging
from tqdm import tqdm
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import set_seed
from sqlalchemy import create_engine, text
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from dataops.config.settings import load_settings
from training.audio_utils import AudioFeatureExtractor, S3Credentials

_TS_PATTERN = re.compile(r"<\|([\d]+(?:\.\d+)?)\|>")
LOGGER = logging.getLogger("align_whisper_timestamps")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@dataclass
class Sample:
    utt_id: int
    audio_uri: str
    original_text: str
    cer: Optional[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align Whisper timestamps for train_utterances")
    parser.add_argument("--sample-size", type=int, default=10000, help="Number of samples to process")
    parser.add_argument("--cer-threshold", type=float, default=0.10, help="Maximum CER to include")
    parser.add_argument("--language", type=str, default="ko", help="Language code")
    parser.add_argument("--model-id", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--include-existing", action="store_true", help="Include rows with existing stt_result_aligned")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Log results but skip DB update")
    parser.add_argument("--db-batch-size", type=int, default=100, help="Rows per DB commit (executemany)")
    return parser.parse_args()


def fetch_samples(
    engine,
    cer_threshold: float,
    sample_size: int,
    include_existing: bool,
    seed: int,
) -> List[Sample]:
    conditions = ["audio_uri IS NOT NULL", "original_text IS NOT NULL", "original_text <> ''"]
    params: Dict[str, object] = {}
    if cer_threshold is not None:
        conditions.append("cer <= :cer_threshold")
        params["cer_threshold"] = cer_threshold
    if not include_existing:
        conditions.append("(stt_result_aligned IS NULL OR stt_result_aligned = '')")

    query = text(
        "SELECT utt_id, audio_uri, original_text, cer FROM train_utterances WHERE "
        + " AND ".join(conditions)
    )

    with engine.connect() as conn:
        rows = conn.execute(query, params).mappings().all()

    records = [Sample(int(r["utt_id"]), r["audio_uri"], r["original_text"], r.get("cer")) for r in rows]
    rng = random.Random(seed)
    rng.shuffle(records)
    if sample_size > 0:
        records = records[:sample_size]
    return records


def split_for_process(samples: List[Sample], accelerator: Accelerator) -> List[Sample]:
    """rank0가 만든 리스트를 모든 rank로 브로드캐스트 후 연속 슬라이스로 분할."""
    if accelerator.num_processes == 1:
        return samples

    if dist.is_available() and dist.is_initialized():
        obj = [samples if accelerator.is_main_process else None]
        dist.broadcast_object_list(obj, src=0)
        samples = obj[0] or []
    else:
        samples = samples if accelerator.is_main_process else []

    world = accelerator.num_processes
    rank = accelerator.process_index
    n = len(samples)
    per = (n + world - 1) // world  # ceil
    start = rank * per
    end = min(n, start + per)
    return samples[start:end]


# ---- helpers ----

def _segments_to_pairs(segments_obj: Any) -> Optional[List[List[Tuple[float, float]]]]:
    """
    segments를 list[list[(start,end),...]]로 정규화 (배치=1 가정).
    다양한 키/형태를 관대하게 처리.
    """
    if segments_obj is None:
        return None

    if isinstance(segments_obj, torch.Tensor):
        arr = segments_obj.detach().cpu().tolist()
        try:
            return [[(float(s), float(e)) for (s, e) in arr]]
        except Exception:
            return None

    if isinstance(segments_obj, (list, tuple)):
        pairs: List[Tuple[float, float]] = []
        for seg in segments_obj:
            s = e = None
            if isinstance(seg, dict):
                for ks, ke in (("start", "end"), ("start_time", "end_time"), ("start_ts", "end_ts")):
                    if ks in seg or ke in seg:
                        s = seg.get(ks); e = seg.get(ke); break
                if s is None and "timestamps" in seg:
                    ts = seg["timestamps"]
                    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
                        if isinstance(ts[0], (list, tuple)) and len(ts[0]) == 2:
                            s, e = ts[0]
                        else:
                            s, e = ts[0], ts[1]
            else:
                for ks, ke in (("start", "end"), ("start_time", "end_time")):
                    if hasattr(seg, ks) or hasattr(seg, ke):
                        s = getattr(seg, ks, None); e = getattr(seg, ke, None); break
                if s is None and hasattr(seg, "timestamps"):
                    ts = getattr(seg, "timestamps")
                    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
                        if isinstance(ts[0], (list, tuple)) and len(ts[0]) == 2:
                            s, e = ts[0]
                        else:
                            s, e = ts[0], ts[1]

            try:
                s = float(s) if s is not None else 0.0
            except Exception:
                s = float(s.item()) if hasattr(s, "item") else 0.0
            try:
                e = float(e) if e is not None else 0.0
            except Exception:
                e = float(e.item()) if hasattr(e, "item") else 0.0

            pairs.append((s, e))
        return [pairs]

    return None


def _normalize_generate_output(generated):
    """
    반환이 dict 또는 ModelOutput일 수 있다.
    - sequences : 토큰 텐서/리스트
    - segments  : 구간 목록(최우선) → _segments_to_pairs로 정규화
    """
    sequences = getattr(generated, "sequences", None)
    if sequences is None and isinstance(generated, dict):
        seq = generated.get("sequences", None)
        if seq is None:
            seq = generated.get("sequences_ids", None)
        if seq is None:
            seq = generated.get("sequence_ids", None)
        sequences = seq

    segments = getattr(generated, "segments", None)
    if segments is None and isinstance(generated, dict):
        segments = generated.get("segments", None)
    ts_list = _segments_to_pairs(segments)

    return sequences, ts_list


def _clean_decoded(text: str) -> str:
    """
    디코딩 결과를 저장 친화적으로 살짝 정리:
    - 양끝 공백 제거
    - 다중 공백을 단일 공백으로 축소(타임토큰 사이 공백은 유지)
    """
    t = text.strip()
    # 토큰 바로 옆 과도한 스페이스 축소
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s*<\|\s*", "<|", t)
    t = re.sub(r"\s*\|\>\s*", "|>", t)
    return t


def _decode_with_timestamps(
    processor: WhisperProcessor,
    token_ids: torch.Tensor,
) -> str:
    """
    토큰을 타임스탬프 포함 문자열로 디코딩. (항상 skip_special_tokens=False / decode_with_timestamps=True)
    """
    decoded = processor.batch_decode(
        token_ids.unsqueeze(0),
        skip_special_tokens=False,
        decode_with_timestamps=True
    )[0]
    return _clean_decoded(decoded)


def _fallback_outer(
    transcript: str,
    start: float,
    end: float,
) -> str:
    return f"<|{max(0.0, start):.2f}|>{transcript.strip()}<|{max(max(0.0, start), end):.2f}|>"


# ---- main ----

def main() -> None:
    args = parse_args()
    accelerator = Accelerator()
    set_seed(args.seed, device_specific=True)

    if accelerator.is_main_process:
        LOGGER.info("Loading settings...")
    settings = load_settings(validate=True)
    credentials = S3Credentials(
        endpoint_url=settings.MINIO_ENDPOINT_URL,
        access_key=settings.MINIO_ACCESS_KEY,
        secret_key=settings.MINIO_SECRET_KEY,
    )
    engine = create_engine(settings.DATABASE_URL)

    if accelerator.is_main_process:
        LOGGER.info("Selecting samples (cer<=%.3f, sample=%d)...", args.cer_threshold, args.sample_size)
        all_samples = fetch_samples(engine, args.cer_threshold, args.sample_size, args.include_existing, args.seed)
        LOGGER.info("Fetched %d candidates", len(all_samples))
    else:
        all_samples = []

    my_samples = split_for_process(all_samples, accelerator)
    if not my_samples:
        LOGGER.warning("Process %d received no samples", accelerator.process_index)
        return

    device = accelerator.device

    if accelerator.is_main_process:
        LOGGER.info("Loading Whisper model %s", args.model_id)

    # 비-main 랭크는 캐시 우선
    model_kwargs = {}
    proc_kwargs = {"language": args.language, "task": "transcribe"}
    if not accelerator.is_main_process:
        model_kwargs["local_files_only"] = True
        proc_kwargs["local_files_only"] = True

    with accelerator.main_process_first():
        processor = WhisperProcessor.from_pretrained(args.model_id, **proc_kwargs)
    with accelerator.main_process_first():
        model = WhisperForConditionalGeneration.from_pretrained(args.model_id, **model_kwargs)

    accelerator.wait_for_everyone()

    model.to(device)
    model.eval()

    # 모델 기본 강제 토큰 해제(특히 <|notimestamps|> 방지)
    try:
        model.generation_config.forced_decoder_ids = None
    except Exception:
        pass

    audio_loader = AudioFeatureExtractor(credentials=credentials)
    update_stmt = text("UPDATE train_utterances SET stt_result_aligned = :aligned WHERE utt_id = :utt_id")

    pending: List[Dict[str, Any]] = []

    def flush_batch():
        nonlocal pending
        if not pending or args.dry_run:
            pending.clear()
            return
        try:
            with engine.begin() as conn:
                conn.execute(update_stmt, pending)  # executemany
        finally:
            pending.clear()

    processed = 0
    skipped = 0
    printed = 0  # 처음 3개 프리뷰

    pbar = tqdm(my_samples, total=len(my_samples), desc="Aligning", dynamic_ncols=True)
    for sample in pbar:
        try:
            waveform, sr = audio_loader.load_waveform(sample.audio_uri)
        except Exception as exc:
            LOGGER.warning("[skip] utt_id=%s load error: %s", sample.utt_id, exc)
            skipped += 1
            pbar.set_postfix(proc=processed, skip=skipped)
            continue

        try:
            # 입력 준비
            inputs = processor(audio=waveform.cpu().numpy(), sampling_rate=sr, return_tensors="pt")
            in_feats = inputs["input_features"].to(device=device, dtype=model.dtype)
            attn = inputs.get("attention_mask", None)
            if attn is not None:
                attn = attn.to(device)

            # generate: language/task로 타임스탬프 활성화
            with torch.no_grad():
                generated = model.generate(
                    input_features=in_feats,
                    attention_mask=attn,
                    language=args.language,
                    task="transcribe",
                    return_timestamps=True,
                    return_dict_in_generate=True,
                    max_new_tokens=256,
                    num_beams=1,
                    do_sample=False,
                    temperature=0.0,
                    use_cache=True,
                    early_stopping=True,
                )

            sequences, ts_pairs = _normalize_generate_output(generated)
            if sequences is None:
                raise RuntimeError("generate() returned without 'sequences'")

            # 배치=1 가정
            token_ids = sequences[0] if isinstance(sequences, (list, tuple)) else sequences[0]
            if not isinstance(token_ids, torch.Tensor):
                token_ids = torch.as_tensor(token_ids, device=device)

            # 1) 디코딩 결과(타임 포함)를 그대로 저장
            decoded = _decode_with_timestamps(processor, token_ids)
            aligned = decoded

            # 2) 혹시라도 타임 토큰이 하나도 없다면 안전 폴백으로 감싼다
            if _TS_PATTERN.search(decoded) is None:
                # segments가 있으면 start/end 추출, 없으면 전체 길이로
                start, end = 0.0, waveform.shape[-1] / float(sr)
                if ts_pairs is not None and len(ts_pairs) > 0 and len(ts_pairs[0]) > 0:
                    pairs = ts_pairs[0]
                    s = float(pairs[0][0]); e = float(pairs[-1][1])
                    if e > s + 1e-3:
                        start, end = s, e
                aligned = _fallback_outer(decoded, start, end)

            # 프리뷰 3건 출력
            if printed < 3:
                LOGGER.info("[preview] utt_id=%s decoded=%s", sample.utt_id, decoded)
                LOGGER.info("[preview] utt_id=%s segments=%s", sample.utt_id, ts_pairs[0] if ts_pairs else None)
                LOGGER.info("[preview] utt_id=%s aligned=%s", sample.utt_id, aligned)
                printed += 1

        except Exception as exc:
            LOGGER.warning("[skip] utt_id=%s inference error: %s", sample.utt_id, exc)
            skipped += 1
            pbar.set_postfix(proc=processed, skip=skipped)
            continue

        processed += 1
        if args.dry_run:
            LOGGER.info("[dry-run] utt_id=%s aligned=%s", sample.utt_id, aligned)
        else:
            pending.append({"aligned": aligned, "utt_id": sample.utt_id})
            if len(pending) >= args.db_batch_size:
                flush_batch()

        pbar.set_postfix(proc=processed, skip=skipped)

    flush_batch()

    stats = torch.tensor([processed, skipped], device=device)
    gathered = accelerator.gather(stats)
    if gathered.ndim == 2:
        processed_total = int(gathered[:, 0].sum().item())
        skipped_total = int(gathered[:, 1].sum().item())
    else:
        processed_total = int(gathered[0].item())
        skipped_total = int(gathered[1].item())

    if accelerator.is_main_process:
        LOGGER.info("Alignment complete. processed=%d skipped=%d", processed_total, skipped_total)


if __name__ == "__main__":
    main()
