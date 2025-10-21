#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import boto3
import botocore

from datasets import Dataset, DatasetDict, load_from_disk

from training.audio_utils import AudioFeatureExtractor
from dataops.io.audio import parse_s3_uri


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
    processor: any
    audio_loader: AudioFeatureExtractor
    text_priority: List[str]
    decoder_prompt_kwargs: Dict


class WhisperDataset:
    """torch.utils.data.Dataset 호환 래퍼. 오디오 URI에서 멜 스펙트로그램을 생성."""

    def __init__(self, dataset: Dataset, config: WhisperDatasetConfig):
        self.dataset = dataset
        self.processor = config.processor
        self.audio_loader = config.audio_loader
        self.text_priority = config.text_priority or _default_text_priority()
        prompt_pairs = self.processor.get_decoder_prompt_ids(**config.decoder_prompt_kwargs)
        self.prompt_ids = [tid for _, tid in prompt_pairs]

    def __len__(self):
        return len(self.dataset)

    def _select_text(self, example: Dict) -> str:
        for key in self.text_priority:
            value = example.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        raise ValueError("No valid text column found for example")

    def __getitem__(self, idx: int) -> Dict:
        example = self.dataset[idx]
        audio_uri = example.get("audio_uri")
        if not isinstance(audio_uri, str) or not audio_uri:
            raise ValueError("audio_uri must be a non-empty string")

        features = self.audio_loader.extract_features(audio_uri)
        text = self._select_text(example)
        token_ids = self.processor.tokenizer(text, add_special_tokens=False).input_ids
        labels = self.prompt_ids + token_ids

        return {
            "input_features": features,
            "labels": labels,
        }


def prepare_datasets(
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset],
    processor,
    audio_loader: AudioFeatureExtractor,
    text_priority: Optional[List[str]] = None,
    decoder_prompt_kwargs: Optional[Dict] = None,
) -> Dict[str, WhisperDataset]:
    config = WhisperDatasetConfig(
        processor=processor,
        audio_loader=audio_loader,
        text_priority=text_priority or _default_text_priority(),
        decoder_prompt_kwargs=decoder_prompt_kwargs
        or {"language": "ko", "task": "transcribe", "no_timestamps": True},
    )

    prepared = {"train": WhisperDataset(train_dataset, config)}
    if eval_dataset is not None:
        prepared["eval"] = WhisperDataset(eval_dataset, config)
    return prepared
