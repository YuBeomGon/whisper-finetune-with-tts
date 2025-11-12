#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_utterances → Hugging Face Dataset 변환 스크립트

예시:
  python -m dataops.scripts.build_hf_dataset \
    --dataset-tag 20240915_v1 \
    --output-dir data/processed/datasets/20240915_v1
  python -m dataops.scripts.31_build_hf_dataset  --config dataops/config/pipelines/dataset_export.yaml   \
      --dataset-tag 20251112_v1     --output-dir data/processed/datasets/20251112_v1 \
          --no-require-approved --save-to-disk
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml
from datasets import Dataset, DatasetDict
from sklearn.model_selection import GroupShuffleSplit
from sqlalchemy import create_engine, text

from dataops.config.settings import load_settings

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG_PATH = ROOT / "config" / "pipelines" / "dataset_export.yaml"
FALLBACK_CFG_PATH = ROOT / "dataops" / "config" / "pipelines" / "dataset_export.yaml"

SUPPORTED_TABLES = [
    "generated_texts",
    "corrected_generated_texts",
    "contextual_generated_texts",
    "policy_sentences"
]


def load_config(path: Path) -> Dict:
    if not path.exists():
        if path == DEFAULT_CFG_PATH and FALLBACK_CFG_PATH.exists():
            path = FALLBACK_CFG_PATH
        else:
            raise FileNotFoundError(f"dataset_export config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build HF dataset from train_utterances")
    parser.add_argument("--dataset-tag", type=str, default=None, help="Dataset identifier (default: timestamp)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG_PATH, help="Path to dataset_export YAML")
    parser.add_argument("--output-dir", type=Path, default=None, help="Base directory to save dataset")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Optional manifest JSONL path")
    parser.add_argument("--tables", nargs="+", default=None, help="Subset of source tables to include")
    parser.add_argument("--cer-threshold", type=float, default=None, help="Override CER threshold")
    parser.add_argument("--min-duration", type=float, default=None, help="Minimum audio duration (seconds)")
    parser.add_argument("--max-duration", type=float, default=None, help="Maximum audio duration (seconds)")
    parser.add_argument("--min-text-length", type=int, default=None, help="Minimum normalized text length")
    parser.add_argument("--max-text-length", type=int, default=None, help="Maximum normalized text length")
    parser.add_argument("--require-approved", action="store_true", help="Force verification_status=approved")
    parser.add_argument("--no-require-approved", action="store_true", help="Disable approval filter")
    parser.add_argument("--val-ratio", type=float, default=None, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=None, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--save-to-disk", action="store_true", help="Save DatasetDict to disk (output_dir)")
    parser.add_argument("--dry-run", action="store_true", help="Show stats without writing files")
    return parser.parse_args()


def apply_filters(
    df: pd.DataFrame,
    cer_threshold: float | None,
    min_duration: float | None,
    max_duration: float | None,
    min_text_length: int | None,
    max_text_length: int | None,
    require_approved: bool,
) -> pd.DataFrame:
    if cer_threshold is not None and "cer" in df.columns:
        df = df[df["cer"].notna() & (df["cer"] <= cer_threshold)]

    if require_approved and "verification_status" in df.columns:
        df = df[df["verification_status"] == "approved"]

    if min_duration is not None:
        df = df[df["duration_sec"].notna() & (df["duration_sec"] >= min_duration)]
    if max_duration is not None:
        df = df[df["duration_sec"].notna() & (df["duration_sec"] <= max_duration)]

    text_series = df["normalized_text"].fillna(df["original_text"])
    if min_text_length is not None:
        df = df[text_series.str.len() >= min_text_length]
    if max_text_length is not None:
        df = df[text_series.str.len() <= max_text_length]

    return df


def fetch_records_for_table(engine, table_name: str) -> pd.DataFrame:
    if table_name not in SUPPORTED_TABLES:
        raise ValueError(f"Unsupported table: {table_name}")

    query = text(
        f"""
        SELECT
            tu.source_table,
            tu.source_id,
            tu.audio_uri,
            tu.original_text,
            tu.normalized_text,
            tu.stt_result_aligned,
            tu.cer,
            tu.duration_sec,
            tu.sample_rate,
            tu.speaker_id,
            tu.batch,
            src.verification_status
        FROM train_utterances AS tu
        JOIN {table_name} AS src
        ON src.generated_id = tu.source_id
        WHERE tu.source_table = :table_name
        """
    )
    df = pd.read_sql(query, engine, params={"table_name": table_name})
    if not df.empty:
        df = df.drop_duplicates(subset=["source_table", "source_id"])
    return df


def make_splits(
    records: List[Dict],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    idx = list(range(len(records)))
    groups = [rec.get("speaker_id") or rec.get("source_table") for rec in records]

    gss = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_idx, test_idx = next(gss.split(idx, groups=groups))

    remaining_groups = [groups[i] for i in train_idx]
    gss_val = GroupShuffleSplit(
        n_splits=1,
        test_size=val_ratio / max(1e-8, (1 - test_ratio)),
        random_state=seed,
    )
    train_rel, val_rel = next(gss_val.split(train_idx, groups=remaining_groups))
    final_train = [train_idx[i] for i in train_rel]
    final_val = [train_idx[i] for i in val_rel]

    return final_train, final_val, list(test_idx)


def prepare_records(df: pd.DataFrame, dataset_tag: str) -> List[Dict]:
    df = df.assign(dataset_tag=dataset_tag)
    fields = [
        "dataset_tag",
        "source_table",
        "source_id",
        "audio_uri",
        "normalized_text",
        "original_text",
        "stt_result_aligned",
        "cer",
        "duration_sec",
        "sample_rate",
        "speaker_id",
        "batch",
        "verification_status",
    ]
    df = df[fields]

    df = df.rename(columns={"original_text": "text"})
    return df.to_dict("records")


def write_manifest(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_dataset_dict(
    records: List[Dict],
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    def subset(indices: List[int]) -> Dataset:
        return Dataset.from_list([records[i] for i in indices])

    dsd = DatasetDict(
        train=subset(train_idx),
        validation=subset(val_idx),
        test=subset(test_idx),
    )
    dsd.save_to_disk(str(output_dir))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    settings = load_settings(validate=True)

    dataset_tag = args.dataset_tag or datetime.now().strftime("%Y%m%dT%H%M%S")
    tables = args.tables or cfg.get("tables", {}).get("source", SUPPORTED_TABLES)
    tables = [t for t in tables if t in SUPPORTED_TABLES]
    if not tables:
        raise ValueError("No valid source tables specified.")

    cer_threshold = args.cer_threshold if args.cer_threshold is not None else cfg.get("cer_threshold")
    min_duration = args.min_duration if args.min_duration is not None else cfg.get("min_duration")
    max_duration = args.max_duration if args.max_duration is not None else cfg.get("max_duration")
    min_text_length = args.min_text_length if args.min_text_length is not None else cfg.get("min_text_length")
    max_text_length = args.max_text_length if args.max_text_length is not None else cfg.get("max_text_length")

    if args.require_approved and args.no_require_approved:
        raise ValueError("Cannot set both --require-approved and --no-require-approved.")
    if args.require_approved:
        require_approved = True
    elif args.no_require_approved:
        require_approved = False
    else:
        require_approved = cfg.get("require_approved", True)

    val_ratio = args.val_ratio if args.val_ratio is not None else cfg.get("splits", {}).get("val_ratio", 0.05)
    test_ratio = args.test_ratio if args.test_ratio is not None else cfg.get("splits", {}).get("test_ratio", 0.05)
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")

    output_dir = args.output_dir or (ROOT / "data" / "processed" / "datasets" / dataset_tag)
    manifest_path = args.manifest_path or (output_dir / "manifest.jsonl")

    engine = create_engine(settings.DATABASE_URL)

    collected = []
    stats: Dict[str, int] = {}
    for table_name in tables:
        df = fetch_records_for_table(engine, table_name)
        df = apply_filters(
            df,
            cer_threshold=cer_threshold,
            min_duration=min_duration,
            max_duration=max_duration,
            min_text_length=min_text_length,
            max_text_length=max_text_length,
            require_approved=require_approved,
        )
        stats[table_name] = len(df)
        if not df.empty:
            collected.append(df)
        print(f"[INFO] {table_name}: {len(df)} rows after filters")

    if not collected:
        print("[WARN] No rows satisfied filters. Exiting.")
        return

    df_all = pd.concat(collected, ignore_index=True)
    records = prepare_records(df_all, dataset_tag=dataset_tag)
    total = len(records)
    print(f"[INFO] Total records: {total}")

    if args.dry_run:
        for table_name, count in stats.items():
            print(f"  - {table_name}: {count}")
        print("[DRY-RUN] No files written.")
        return

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(records, manifest_path)
    print(f"[OK] Manifest written to {manifest_path}")

    if args.save_to_disk:
        train_idx, val_idx, test_idx = make_splits(records, val_ratio, test_ratio, seed=args.seed)
        save_dataset_dict(records, train_idx, val_idx, test_idx, output_dir=output_dir)
        print(f"[OK] Dataset saved to {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
