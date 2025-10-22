#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
import torch

try:
    from audiomentations import Compose, TimeStretch
    _HAS_AUDIO_AUG = True
except Exception:
    _HAS_AUDIO_AUG = False


@dataclass
class AugmentConfig:
    # Waveform time-stretch
    timestretch_enabled: bool = True
    timestretch_p: float = 0.2
    ts_min_rate: float = 1.10
    ts_max_rate: float = 1.35
    allow_on_timestamps: bool = True  # timestamps 라벨에도 허용 (요구사항)

    # SpecAugment (mel)
    specaugment_enabled: bool = True
    # no-timestamps 모드
    nt_time_mask_param: int = 40
    nt_num_time_masks: int = 2
    nt_freq_mask_param: int = 15
    nt_num_freq_masks: int = 2
    # timestamps 모드(보수)
    ts_time_mask_param: int = 20
    ts_num_time_masks: int = 1
    ts_freq_mask_param: int = 10
    ts_num_freq_masks: int = 1
    # time mask를 활성 구간에서만 적용
    spec_active_only: bool = True

    # 재현성
    seed: Optional[int] = None


class Augmentor:
    """
    파형/멜 증강을 일원화해 관리하는 경량 모듈.
    label_mode ∈ {"timestamps", "no_timestamps"}에 따라 강도/적용을 분기.
    """
    def __init__(self, cfg: AugmentConfig, for_train: bool = True):
        self.cfg = cfg
        self.for_train = for_train
        self.rng = np.random.default_rng(cfg.seed)
        self._init_time_stretch()
        # 간단 통계
        self._stats = {
            "wave_timestretch_trials": 0,
            "wave_timestretch_applied": 0,
            "spec_time_masks_applied": 0,
            "spec_freq_masks_applied": 0,
        }

    # ---------- public API ----------
    def augment_waveform(self, wav: np.ndarray, sr: int, *, label_mode: str) -> np.ndarray:
        """
        wav: float32 1D (mono), arbitrary length (pad_or_trim은 호출부에서 수행)
        """
        if (not self.for_train) or (not self.cfg.timestretch_enabled) or (not _HAS_AUDIO_AUG):
            return wav

        # timestamps에도 허용 (요구사항), 필요시 차단 옵션 사용
        if label_mode == "timestamps" and not self.cfg.allow_on_timestamps:
            return wav

        self._stats["wave_timestretch_trials"] += 1
        if self.rng.random() >= float(self.cfg.timestretch_p):
            return wav

        # audiomentations는 numpy 1D를 받음
        aug = self._ts_aug
        try:
            out = aug(samples=wav, sample_rate=sr).astype(np.float32, copy=False)
            self._stats["wave_timestretch_applied"] += 1
            return out
        except Exception:
            # 증강 실패 시 원본 반환(로버스트)
            return wav

    def augment_mel(self, mel: np.ndarray, *, label_mode: str) -> np.ndarray:
        """
        mel: float32 (F, T)
        """
        if (not self.for_train) or (not self.cfg.specaugment_enabled):
            return mel

        F, T = mel.shape
        t = torch.as_tensor(mel, dtype=torch.float32)

        # 모드별 파라미터 선택
        if label_mode == "timestamps":
            tmask_w = max(int(self.cfg.ts_time_mask_param), 0)
            tmask_n = max(int(self.cfg.ts_num_time_masks), 0)
            fmask_w = max(int(self.cfg.ts_freq_mask_param), 0)
            fmask_n = max(int(self.cfg.ts_num_freq_masks), 0)
        else:
            tmask_w = max(int(self.cfg.nt_time_mask_param), 0)
            tmask_n = max(int(self.cfg.nt_num_time_masks), 0)
            fmask_w = max(int(self.cfg.nt_freq_mask_param), 0)
            fmask_n = max(int(self.cfg.nt_num_freq_masks), 0)

        # time-mask를 활성 프레임 내로만 제한
        if self.cfg.spec_active_only:
            with torch.no_grad():
                energy = t.mean(dim=0)  # (T,)
                # 하위 분위 기반 바닥선
                floor = torch.quantile(energy, q=0.02)
                nz = torch.nonzero(energy > floor + 1e-6).squeeze(-1)
                if nz.numel() == 0:
                    T_eff = 0
                else:
                    T_eff = int(nz[-1].item() + 1)
                margin = min(50, int(0.05 * max(T_eff, 1)))  # 최대 ~0.5s
                T_eff = min(T, T_eff + margin)
        else:
            T_eff = T

        fill = float(t.mean().item())

        # time masks
        for _ in range(tmask_n):
            if T_eff <= 1 or tmask_w <= 0:
                break
            w = int(self.rng.integers(1, min(tmask_w, T_eff - 1) + 1))
            if w >= T_eff:
                continue
            s = int(self.rng.integers(0, T_eff - w + 1))
            t[:, s:s + w] = fill
            self._stats["spec_time_masks_applied"] += 1

        # freq masks
        for _ in range(fmask_n):
            if F <= 1 or fmask_w <= 0:
                break
            w = int(self.rng.integers(1, min(fmask_w, F - 1) + 1))
            if w >= F:
                continue
            s = int(self.rng.integers(0, F - w + 1))
            t[s:s + w, :] = fill
            self._stats["spec_freq_masks_applied"] += 1

        return t.cpu().numpy().astype(np.float32, copy=False)

    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def reset_stats(self) -> None:
        for k in self._stats:
            self._stats[k] = 0

    # ---------- internal ----------
    def _init_time_stretch(self):
        if (not _HAS_AUDIO_AUG) or (not self.cfg.timestretch_enabled):
            self._ts_aug = None
            return
        # 빠르게만: [min_rate, max_rate]
        self._ts_aug = Compose([
            TimeStretch(
                min_rate=float(self.cfg.ts_min_rate),
                max_rate=float(self.cfg.ts_max_rate),
                p=1.0,  # 확률은 외부에서 처리
                leave_length_unchanged=False,
            )
        ])
