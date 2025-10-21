#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List

import torch
from peft import LoraConfig, get_peft_model

ALLOWED_INPUT_KEYS = {
    "input_features",
    "labels",
    "decoder_input_ids",
    "decoder_attention_mask",
    "past_key_values",
    "use_cache",
    "output_attentions",
    "output_hidden_states",
    "return_dict",
    "head_mask",
    "decoder_head_mask",
    "cross_attn_head_mask",
    "encoder_outputs",
}


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor, model_dtype: torch.dtype | None = None):
        self.processor = processor
        self.model_dtype = model_dtype

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features = []
        for feature in features:
            tensor = torch.tensor(feature["input_features"], dtype=torch.float32)
            input_features.append(tensor)
        inputs = torch.stack(input_features, dim=0)
        if self.model_dtype is not None:
            inputs = inputs.to(self.model_dtype)

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100).to(torch.long)

        return {
            "input_features": inputs,
            "labels": labels,
        }


def add_lora_to_decoder_self_attn(model, r=8, alpha=16, dropout=0.05):
    target_modules: List[str] = []
    for i, _ in enumerate(model.model.decoder.layers):
        base = f"model.decoder.layers.{i}.self_attn"
        target_modules += [
            f"{base}.q_proj",
            f"{base}.k_proj",
            f"{base}.v_proj",
            f"{base}.out_proj",
        ]
    for i, _ in enumerate(model.model.decoder.layers):
        base = f"model.decoder.layers.{i}.encoder_attn"
        target_modules += [
            f"{base}.q_proj",
            f"{base}.k_proj",
            f"{base}.v_proj",
            f"{base}.out_proj",
        ]
    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        inference_mode=False,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    return model


def freeze_whisper_for_text_only_lora(model, ln_policy: str = "all"):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    for param in base.parameters():
        param.requires_grad_(False)

    if hasattr(base, "proj_out"):
        for param in base.proj_out.parameters():
            param.requires_grad_(False)

    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)

    if not (hasattr(base, "model") and hasattr(base.model, "decoder") and hasattr(base.model.decoder, "layers")):
        raise RuntimeError("Decoder layers not found on base model.")

    for layer in base.model.decoder.layers:
        if ln_policy in ("final", "final+cross", "all") and hasattr(layer, "final_layer_norm"):
            for param in layer.final_layer_norm.parameters():
                param.requires_grad_(True)
        if ln_policy in ("cross", "final+cross", "all") and hasattr(layer, "encoder_attn_layer_norm"):
            for param in layer.encoder_attn_layer_norm.parameters():
                param.requires_grad_(True)
        if ln_policy == "all" and hasattr(layer, "self_attn_layer_norm"):
            for param in layer.self_attn_layer_norm.parameters():
                param.requires_grad_(True)


def sanitize_model_forward(model):
    def _sanitize(kwargs: Dict) -> Dict:
        return {k: v for k, v in kwargs.items() if k in ALLOWED_INPUT_KEYS}

    original_forward = model.forward

    def patched_forward(*args, **kwargs):
        return original_forward(*args, **_sanitize(kwargs))

    model.forward = patched_forward

    base = model.get_base_model() if hasattr(model, "get_base_model") else getattr(model, "base_model", None)
    if base is not None and hasattr(base, "forward"):
        base_forward = base.forward

        def patched_base_forward(*args, **kwargs):
            return base_forward(*args, **_sanitize(kwargs))

        base.forward = patched_base_forward

    return model
