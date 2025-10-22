#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict, List, Optional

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


def _collect_decoder_target_modules(model, *,
                                    self_attn_qkv: bool,
                                    self_attn_out: bool,
                                    cross_attn_qkv: bool,
                                    cross_attn_out: bool,
                                    mlp: bool) -> List[str]:
    """
    Whisper 디코더의 각 층에서 LoRA를 붙일 모듈 경로를 수집한다.
    - self_attn: q_proj / k_proj / v_proj / out_proj
    - encoder_attn: q_proj / k_proj / v_proj / out_proj
    - mlp: fc1 / fc2
    """
    # 디코더 레이어 수 파악
    try:
        num_layers = len(model.model.decoder.layers)
    except Exception as e:
        raise RuntimeError(f"Decoder layers not found: {e}")

    targets: List[str] = []
    for i in range(num_layers):
        if self_attn_qkv:
            base = f"model.decoder.layers.{i}.self_attn"
            targets += [f"{base}.q_proj", f"{base}.k_proj", f"{base}.v_proj"]
        if self_attn_out:
            targets += [f"model.decoder.layers.{i}.self_attn.out_proj"]
        if cross_attn_qkv:
            base = f"model.decoder.layers.{i}.encoder_attn"
            targets += [f"{base}.q_proj", f"{base}.k_proj", f"{base}.v_proj"]
        if cross_attn_out:
            targets += [f"model.decoder.layers.{i}.encoder_attn.out_proj"]
        if mlp:
            targets += [f"model.decoder.layers.{i}.fc1", f"model.decoder.layers.{i}.fc2"]
    # 중복 제거
    targets = sorted(set(targets))
    if not targets:
        raise ValueError("No LoRA target modules selected. Check lora.targets in your config.")
    return targets


def add_lora_to_decoder(
    model,
    *,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    targets: Optional[Dict[str, bool]] = None,
):
    """
    LoRA를 Whisper 디코더의 선택된 선형층에 부착한다.
    targets:
      {
        "self_attn_qkv": True,
        "self_attn_out": True,
        "cross_attn_qkv": True,
        "cross_attn_out": True,
        "mlp": False
      }
    """
    targets = targets or {}
    self_attn_qkv = bool(targets.get("self_attn_qkv", True))
    self_attn_out = bool(targets.get("self_attn_out", True))
    cross_attn_qkv = bool(targets.get("cross_attn_qkv", True))
    cross_attn_out = bool(targets.get("cross_attn_out", True))
    mlp = bool(targets.get("mlp", False))

    target_modules = _collect_decoder_target_modules(
        model,
        self_attn_qkv=self_attn_qkv,
        self_attn_out=self_attn_out,
        cross_attn_qkv=cross_attn_qkv,
        cross_attn_out=cross_attn_out,
        mlp=mlp,
    )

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


# (하위호환) 기존 함수: self/cross attn에만 LoRA 부착, MLP는 제외
def add_lora_to_decoder_self_attn(model, r=8, alpha=16, dropout=0.05):
    return add_lora_to_decoder(
        model,
        r=r,
        alpha=alpha,
        dropout=dropout,
        targets={
            "self_attn_qkv": True,
            "self_attn_out": True,
            "cross_attn_qkv": True,
            "cross_attn_out": True,
            "mlp": False,
        },
    )


def freeze_whisper_for_text_only_lora(model, ln_policy: str = "all"):
    """
    - 인코더 전체 동결
    - 디코더의 LoRA 파라미터(lora_A/lora_B)만 학습
    - LayerNorm 학습 정책(ln_policy)으로 디코더 일부/전체 LN을 해제
      ln_policy ∈ {"none","final","cross","final+cross","all"}
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    # 1) 전체 동결
    for param in base.parameters():
        param.requires_grad_(False)

    # 2) 출력 투영도 동결
    if hasattr(base, "proj_out"):
        for param in base.proj_out.parameters():
            param.requires_grad_(False)

    # 3) LoRA A/B는 학습 가능
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)

    if not (hasattr(base, "model") and hasattr(base.model, "decoder") and hasattr(base.model.decoder, "layers")):
        raise RuntimeError("Decoder layers not found on base model.")

    # 4) LayerNorm 학습 정책
    ln_policy = (ln_policy or "none").lower()
    if ln_policy not in {"none", "final", "cross", "final+cross", "all"}:
        raise ValueError(f"Invalid ln_policy: {ln_policy}")

    if ln_policy != "none":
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
    """
    허깅페이스 Trainer 버전/인자 차이로 인한 forward 키 충돌을 방지.
    """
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
