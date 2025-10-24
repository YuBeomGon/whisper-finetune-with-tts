#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_from_disk

from transformers import WhisperProcessor  # 타입 힌트용 (선택)

from training.audio_utils import AudioFeatureExtractor, pad_or_trim, log_mel_spectrogram
from training.augment import Augmentor


def load_dataset(dataset_dir: Optional[Path], manifest_path: Optional[Path]) -> DatasetDict:
    dataset_dir = Path(dataset_dir) if dataset_dir else None
    if dataset_dir and dataset_dir.exists():
        return load_from_disk(str(dataset_dir))

    if manifest_path is None:
        raise RuntimeError("Dataset directory not found and no manifest path provided.")

    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise RuntimeError(f"Manifest file not found: {manifest_path}")

    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"No entries found in manifest: {manifest_path}")

    dataset = Dataset.from_list(records)
    return DatasetDict({"train": dataset})


def _default_text_priority() -> List[str]:
    return ["text", "normalized_text", "original_text"]


@dataclass
class WhisperDatasetConfig:
    processor: WhisperProcessor
    audio_loader: AudioFeatureExtractor
    text_priority: List[str]
    decoder_prompt_kwargs: Dict
    augmentor: Optional[Augmentor] = None
    for_train: bool = True


class WhisperDataset:
    """torch.utils.data.Dataset 호환 래퍼. 오디오 URI에서 멜 스펙트로그램을 생성."""
    _TT = re.compile(r"<\|([0-9]+(?:\.[0-9]+)?)\|>")

    def __init__(self, dataset: Dataset, config: WhisperDatasetConfig):
        self.dataset = dataset
        self.processor = config.processor
        self.audio_loader = config.audio_loader
        self.text_priority = config.text_priority or _default_text_priority()
        self.decoder_prompt_kwargs = config.decoder_prompt_kwargs or {}
        self.augmentor = config.augmentor
        self.for_train = bool(config.for_train)
        # 프롬프트 캐시: {no_timestamps_bool: ids}
        self._prompt_cache: Dict[bool, List[int]] = {}

    def __len__(self):
        return len(self.dataset)

    def _select_text(self, example: Dict) -> str:
        for key in self.text_priority:
            value = example.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        raise ValueError("No valid text column found for example")

    def _parse_single_span(self, s: str) -> Optional[tuple]:
        """
        s 전체가 <|t0|>문장<|t1|> 형태(정확히 2개의 토큰, 앞/뒤에만 존재)인지 검사.
        맞으면 (t0, text, t1) 반환, 아니면 None.
        """
        if not isinstance(s, str) or not s:
            return None
        matches = list(self._TT.finditer(s))
        if len(matches) != 2:
            return None
        m0, m1 = matches[0], matches[1]
        # 앞/뒤에만 토큰 존재해야 함
        if m0.start() != 0 or m1.end() != len(s):
            return None
        t0 = float(m0.group(1))
        t1 = float(m1.group(1))
        inner = s[m0.end():m1.start()].strip()
        if not inner:
            return None
        if t1 <= t0:
            return None
        return (t0, inner, t1)

    def _get_prompt_ids(self, *, no_timestamps: bool) -> List[int]:
        key = bool(no_timestamps)
        if key in self._prompt_cache:
            return self._prompt_cache[key]
        prompt = self.processor.get_decoder_prompt_ids(
            **{**self.decoder_prompt_kwargs, "no_timestamps": no_timestamps}
        )
        # 호환 처리: [(name,id), ...] 또는 [id, ...]
        if isinstance(prompt, (list, tuple)) and prompt and isinstance(prompt[0], (list, tuple)) and len(prompt[0]) == 2:
            ids = [tid for _, tid in prompt]
        else:
            ids = list(prompt) if prompt is not None else []
        self._prompt_cache[key] = ids
        return ids

    def _timestamp_token_id(self, t_seconds: float) -> Optional[int]:
        """
        Whisper 시간 토큰은 0.00~30.00초, 0.02초 간격.
        초 단위를 0.02로 양자화한 뒤 토큰 문자열로 변환 → id 반환.
        """
        step = 0.02
        t = max(0.0, min(30.0, float(t_seconds)))
        q = round(t / step) * step
        token_str = f"<|{q:.2f}|>"
        tid = self.processor.tokenizer.convert_tokens_to_ids(token_str)
        return None if tid is None or tid < 0 else int(tid)

    def __getitem__(self, idx: int) -> Dict:
        example = self.dataset[idx]
        audio_uri = example.get("audio_uri")
        if not isinstance(audio_uri, str) or not audio_uri:
            raise ValueError("audio_uri must be a non-empty string")

        # 1) 라벨 모드 결정
        aligned = example.get("stt_result_aligned") or ""
        parsed = self._parse_single_span(aligned)
        if parsed is not None:
            label_mode = "timestamps"
            t0, inner_text, t1 = parsed
        else:
            label_mode = "no_timestamps"
            t0 = t1 = None

        # 2) 파형 로드 & (p) time-stretch
        waveform, sr = self.audio_loader.load_waveform(audio_uri)  # torch.Tensor [T], sr
        w = waveform.detach().cpu().numpy().astype(np.float32, copy=False)
        if self.augmentor is not None and self.for_train:
            w = self.augmentor.augment_waveform(w, sr, label_mode=label_mode)

        # pad_or_trim + 멜
        wt = torch.as_tensor(w, dtype=torch.float32)
        wt = pad_or_trim(wt)  # 30s 고정
        mel = log_mel_spectrogram(wt)  # torch [F, T]
        mel_np = mel.cpu().numpy().astype(np.float32, copy=False)

        # 3) SpecAugment (mel)
        if self.augmentor is not None and self.for_train:
            mel_np = self.augmentor.augment_mel(mel_np, label_mode=label_mode)

        # 4) 라벨 구성
        text = self._select_text(example)
        
        # 5) 맨 앞에 공백 추가
        text_norm = (" " + text.lstrip()) if isinstance(text, str) else " "
        text_ids = self.processor.tokenizer(text_norm, add_special_tokens=False).input_ids
        eot_id = getattr(self.processor.tokenizer, "eot", None)
        if not isinstance(eot_id, int):
            eot_id = getattr(self.processor.tokenizer, "eos_token_id", None)

        if label_mode == "timestamps":
            prompt_ids = self._get_prompt_ids(no_timestamps=False)
            s_id = self._timestamp_token_id(t0) if t0 is not None else None
            e_id = self._timestamp_token_id(t1) if t1 is not None else None
            if s_id is None or e_id is None:
                # 방어: 토큰 변환 실패 시 no-timestamps로 폴백
                prompt_ids = self._get_prompt_ids(no_timestamps=True)
                labels = prompt_ids + text_ids + ([eot_id] if isinstance(eot_id, int) else [])
            else:
                labels = prompt_ids + [s_id] + text_ids + [e_id] + ([eot_id] if isinstance(eot_id, int) else [])
        else:
            prompt_ids = self._get_prompt_ids(no_timestamps=True)
            labels = prompt_ids + text_ids + ([eot_id] if isinstance(eot_id, int) else [])

        return {
            "input_features": mel_np,
            "labels": labels,
        }


def prepare_datasets(
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset],
    processor,
    audio_loader: AudioFeatureExtractor,
    text_priority: Optional[List[str]] = None,
    decoder_prompt_kwargs: Optional[Dict] = None,
    augmentor: Optional[Augmentor] = None,
) -> Dict[str, WhisperDataset]:
    train_cfg = WhisperDatasetConfig(
        processor=processor,
        audio_loader=audio_loader,
        text_priority=text_priority or _default_text_priority(),
        decoder_prompt_kwargs=decoder_prompt_kwargs
        or {"language": "ko", "task": "transcribe", "no_timestamps": True},
        augmentor=augmentor,
        for_train=True,
    )

    prepared = {"train": WhisperDataset(train_dataset, train_cfg)}
    if eval_dataset is not None:
        eval_cfg = WhisperDatasetConfig(
            processor=processor,
            audio_loader=audio_loader,
            text_priority=text_priority or _default_text_priority(),
            decoder_prompt_kwargs=decoder_prompt_kwargs
            or {"language": "ko", "task": "transcribe", "no_timestamps": True},
            augmentor=None,
            for_train=False,
        )
        prepared["eval"] = WhisperDataset(eval_dataset, eval_cfg)
    return prepared
