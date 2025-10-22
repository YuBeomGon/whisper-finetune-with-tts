#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional


import torch
import yaml
from transformers import (
    Trainer,
    TrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataops.config.settings import load_settings
from training.audio_utils import AudioFeatureExtractor, S3Credentials
from training.data_utils import load_dataset, prepare_datasets
from training.lora_utils import (
    DataCollatorSpeechSeq2SeqWithPadding,
    add_lora_to_decoder,          # ← 변경
    freeze_whisper_for_text_only_lora,
    sanitize_model_forward,
)
from training.augment import Augmentor, AugmentConfig

LOGGER = logging.getLogger("training.train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_yaml_config(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        LOGGER.warning("Config file not found at %s. Falling back to CLI args only.", path)
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve(value_cli, config_section: Dict[str, Any], key: str, default=None):
    if value_cli is not None:
        return value_cli
    if config_section and key in config_section and config_section[key] is not None:
        return config_section[key]
    return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA on synthetic TTS data")
    parser.add_argument("--config", type=Path, default=Path("conf/training/whisper_lora.yaml"), help="Path to YAML config")

    # Allow CLI overrides (optional). When absent, values come from YAML.
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override dataset directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Override manifest JSONL path")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--lang", type=str, default=None)
    parser.add_argument("--ln-policy", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)

    # Training hyperparameters (optional overrides)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--report-to", type=str, default=None)
    parser.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.set_defaults(gradient_checkpointing=None)
    parser.add_argument("--dataloader-num-workers", type=int, default=None)
    parser.add_argument("--fp16", dest="fp16", action="store_true")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.set_defaults(fp16=None)
    parser.add_argument("--bf16", dest="bf16", action="store_true")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.set_defaults(bf16=None)

    # LoRA configuration overrides
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)

    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    return parser.parse_args()


def resolve_dtype(fp16_flag: Optional[bool], bf16_flag: Optional[bool]) -> tuple[torch.dtype, bool, bool]:
    if fp16_flag and bf16_flag:
        raise ValueError("Specify at most one of --fp16/--bf16.")

    if bf16_flag:
        return torch.bfloat16, False, True
    if fp16_flag:
        return torch.float16, True, False

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16, False, True
        return torch.float16, True, False
    return torch.float32, False, False


def maybe_select_subset(dataset, max_samples: Optional[int]):
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    indices = list(range(max_samples))
    return dataset.select(indices)


def main() -> None:
    args = parse_args()

    config = load_yaml_config(args.config)
    if config:
        LOGGER.info("Loaded config from %s", args.config)
    model_cfg = config.get("model", {})
    lora_cfg = config.get("lora", {})
    data_cfg = config.get("data", {})
    train_cfg = config.get("train", {})
    runtime_cfg = config.get("runtime", {})

    dataset_dir = resolve(
        args.dataset_dir, data_cfg, "dataset_dir", default=None
    )
    manifest_path = resolve(
        args.manifest, data_cfg, "manifest", default=None
    )
    if dataset_dir is not None:
        dataset_dir = Path(dataset_dir)
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
    if dataset_dir is None and manifest_path is None:
        raise ValueError("At least one of dataset_dir or manifest must be provided (via config or CLI).")

    model_id = resolve(args.model_id, model_cfg, "id", default="openai/whisper-large-v3-turbo")
    language = resolve(args.lang, model_cfg, "language", default="ko")
    ln_policy = resolve(args.ln_policy, model_cfg, "ln_policy", default="all")

    output_dir = resolve(args.output_dir, runtime_cfg, "output_dir", default="runs/whisper_lora_out")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = resolve(args.seed, runtime_cfg, "seed", default=42)
    torch.manual_seed(seed)

    LOGGER.info("Loading configuration and credentials...")
    settings = load_settings(validate=True)
    credentials = S3Credentials(
        endpoint_url=settings.MINIO_ENDPOINT_URL,
        access_key=settings.MINIO_ACCESS_KEY,
        secret_key=settings.MINIO_SECRET_KEY,
    )
    audio_loader = AudioFeatureExtractor(credentials=credentials)

    LOGGER.info("Loading dataset...")
    dataset = load_dataset(dataset_dir, manifest_path)

    processor = WhisperProcessor.from_pretrained(
        model_id,
        language=language,
        task="transcribe",
    )

    text_priority = resolve(None, data_cfg, "text_priority", default=None)

    decoder_prompt_kwargs = resolve(
        None,
        data_cfg,
        "decoder_prompt",
        default={"language": language, "task": "transcribe", "no_timestamps": True},
    )
    hf_train = dataset["train"]
    hf_eval = dataset.get("validation") or dataset.get("test")

    max_train_samples = resolve(args.max_train_samples, train_cfg, "max_train_samples", default=None)
    max_eval_samples = resolve(args.max_eval_samples, train_cfg, "max_eval_samples", default=None)

    hf_train = maybe_select_subset(hf_train, max_train_samples)
    if hf_eval is not None:
        hf_eval = maybe_select_subset(hf_eval, max_eval_samples)
        
    # ----- Augmentor 구성 (data.augment 섹션) -----
    aug_cfg_dict = (data_cfg or {}).get("augment", {}) or {}
    augment_cfg = AugmentConfig(
        timestretch_enabled=aug_cfg_dict.get("timestretch_enabled", True),
        timestretch_p=aug_cfg_dict.get("timestretch_p", 0.2),
        ts_min_rate=aug_cfg_dict.get("ts_min_rate", 1.10),
        ts_max_rate=aug_cfg_dict.get("ts_max_rate", 1.35),
        allow_on_timestamps=aug_cfg_dict.get("allow_on_timestamps", True),
        specaugment_enabled=aug_cfg_dict.get("specaugment_enabled", True),
        nt_time_mask_param=aug_cfg_dict.get("nt_time_mask_param", 40),
        nt_num_time_masks=aug_cfg_dict.get("nt_num_time_masks", 2),
        nt_freq_mask_param=aug_cfg_dict.get("nt_freq_mask_param", 15),
        nt_num_freq_masks=aug_cfg_dict.get("nt_num_freq_masks", 2),
        ts_time_mask_param=aug_cfg_dict.get("ts_time_mask_param", 20),
        ts_num_time_masks=aug_cfg_dict.get("ts_num_time_masks", 1),
        ts_freq_mask_param=aug_cfg_dict.get("ts_freq_mask_param", 10),
        ts_num_freq_masks=aug_cfg_dict.get("ts_num_freq_masks", 1),
        spec_active_only=aug_cfg_dict.get("spec_active_only", True),
        seed=resolve(None, runtime_cfg, "seed", default=42),
    )
    train_augmentor = Augmentor(augment_cfg, for_train=True)        

    prepared = prepare_datasets(
        train_dataset=hf_train,
        eval_dataset=hf_eval,
        processor=processor,
        audio_loader=audio_loader,
        text_priority=text_priority,
        decoder_prompt_kwargs=decoder_prompt_kwargs,
        augmentor=train_augmentor,
    )

    train_dataset = prepared["train"]
    eval_dataset = prepared.get("eval")

    LOGGER.info(
        "Datasets ready. train=%d, eval=%s",
        len(train_dataset),
        len(eval_dataset) if eval_dataset is not None else "None",
    )

    LOGGER.info("Loading base model: %s", model_id)
    fp16_flag = resolve(args.fp16, train_cfg, "fp16", default=None)
    bf16_flag = resolve(args.bf16, train_cfg, "bf16", default=None)
    torch_dtype, use_fp16, use_bf16 = resolve_dtype(fp16_flag, bf16_flag)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    
    # --- LoRA 주입 대상 선택 (YAML: lora.targets) ---
    targets_cfg = (lora_cfg or {}).get("targets", {}) or {}
    targets = {
        "self_attn_qkv": bool(targets_cfg.get("self_attn_qkv", True)),
        "self_attn_out": bool(targets_cfg.get("self_attn_out", True)),
        "cross_attn_qkv": bool(targets_cfg.get("cross_attn_qkv", True)),
        "cross_attn_out": bool(targets_cfg.get("cross_attn_out", True)),
        "mlp": bool(targets_cfg.get("mlp", False)),
    }    

    # --- LoRA 부착 ---
    model = add_lora_to_decoder(
        model,
        r=resolve(args.lora_r, lora_cfg, "r", default=8),
        alpha=resolve(args.lora_alpha, lora_cfg, "alpha", default=16),
        dropout=resolve(args.lora_dropout, lora_cfg, "dropout", default=0.1),
        targets=targets,
    )
    
    # --- LayerNorm 학습 정책 (우선순위: CLI --ln-policy > lora.ln_train_policy > model.ln_policy) ---
    ln_policy_from_cli = args.ln_policy
    ln_policy_from_lora = (lora_cfg or {}).get("ln_train_policy", None)
    ln_policy_from_model = model_cfg.get("ln_policy", "all")
    ln_policy = ln_policy_from_cli if ln_policy_from_cli is not None else (ln_policy_from_lora or ln_policy_from_model)
        
    freeze_whisper_for_text_only_lora(model, ln_policy=ln_policy)
    model = sanitize_model_forward(model)
    
    print(model)

    trainable_params = [
        (name, param.numel())
        for name, param in model.named_parameters()
        if param.requires_grad
    ]
    total_trainable = sum(n for _, n in trainable_params)
    LOGGER.info(
        "Trainable parameters: %d tensors, %.2fM params",
        len(trainable_params),
        total_trainable / 1e6,
    )
    if not trainable_params:
        raise RuntimeError(
            "No trainable parameters detected after LoRA injection. Check LoRA configuration."
        )

    gradient_checkpointing = resolve(args.gradient_checkpointing, train_cfg, "gradient_checkpointing", default=False)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    else:
        model.config.use_cache = True

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        model_dtype=torch_dtype if torch_dtype in (torch.float16, torch.bfloat16) else None,
    )

    num_train_epochs = resolve(args.num_train_epochs, train_cfg, "num_train_epochs", default=2.0)
    learning_rate = resolve(args.learning_rate, train_cfg, "learning_rate", default=1e-4)
    per_device_train_batch_size = resolve(args.per_device_train_batch_size, train_cfg, "per_device_train_batch_size", default=8)
    per_device_eval_batch_size = resolve(args.per_device_eval_batch_size, train_cfg, "per_device_eval_batch_size", default=8)
    gradient_accumulation_steps = resolve(args.gradient_accumulation_steps, train_cfg, "gradient_accumulation_steps", default=1)
    weight_decay = resolve(args.weight_decay, train_cfg, "weight_decay", default=0.0)
    warmup_steps = resolve(args.warmup_steps, train_cfg, "warmup_steps", default=0)
    logging_steps = resolve(args.logging_steps, train_cfg, "logging_steps", default=100)
    eval_steps = resolve(args.eval_steps, train_cfg, "eval_steps", default=500)
    save_steps = resolve(args.save_steps, train_cfg, "save_steps", default=500)
    save_total_limit = resolve(args.save_total_limit, train_cfg, "save_total_limit", default=5)
    report_to = resolve(args.report_to, train_cfg, "report_to", default="none")
    dataloader_num_workers = resolve(args.dataloader_num_workers, train_cfg, "dataloader_num_workers", default=0)

    evaluation_strategy = "steps" if eval_dataset is not None and eval_steps and eval_steps > 0 else "no"

    LOGGER.info(
        "Training config: epochs=%s lr=%s train_bs=%s eval_bs=%s grad_acc=%s",
        num_train_epochs,
        learning_rate,
        per_device_train_batch_size,
        per_device_eval_batch_size,
        gradient_accumulation_steps,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        logging_steps=logging_steps,
        eval_steps=eval_steps if evaluation_strategy != "no" else None,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        eval_strategy=evaluation_strategy,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=gradient_checkpointing,
        dataloader_num_workers=dataloader_num_workers,
        report_to=report_to,
        remove_unused_columns=False,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        tokenizer=processor.feature_extractor,  # ensures feature extractor config saved
    )

    LOGGER.info("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    LOGGER.info("Training completed.")

    LOGGER.info("Saving model and processor to %s", output_dir)
    trainer.model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
