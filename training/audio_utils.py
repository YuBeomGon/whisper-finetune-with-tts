#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as TAF

try:
    import librosa
except Exception:  # pragma: no cover - optional dependency
    librosa = None

from dataops.io.audio import parse_s3_uri

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 30
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE
N_FRAMES = N_SAMPLES // HOP_LENGTH


@lru_cache(maxsize=None)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    if librosa is None:
        raise ImportError("librosa is required to generate mel filterbanks. Please `pip install librosa`.")
    mel = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    return torch.from_numpy(mel).to(torch.float32)


def pad_or_trim(audio: torch.Tensor, length: int = N_SAMPLES) -> torch.Tensor:
    if audio.size(-1) > length:
        audio = audio[..., :length]
    if audio.size(-1) < length:
        pad = length - audio.size(-1)
        audio = F.pad(audio, (0, pad))
    return audio


def log_mel_spectrogram(audio: torch.Tensor, n_mels: int = 128) -> torch.Tensor:
    audio = pad_or_trim(audio)
    window = torch.hann_window(N_FFT, device=audio.device, dtype=audio.dtype)
    stft = torch.stft(audio, N_FFT, HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    mel_filters = _mel_filterbank(SAMPLE_RATE, N_FFT, n_mels).to(magnitudes.device)
    mel_spec = torch.matmul(mel_filters, magnitudes)
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec


@dataclass
class S3Credentials:
    endpoint_url: str
    access_key: str
    secret_key: str


class AudioFeatureExtractor:
    def __init__(
        self,
        credentials: Optional[S3Credentials],
        target_sr: int = SAMPLE_RATE,
    ):
        self._credentials = credentials
        self._target_sr = target_sr
        self._client = None

    def __getstate__(self):
        return {"_credentials": self._credentials, "_target_sr": self._target_sr}

    def __setstate__(self, state):
        self._credentials = state.get("_credentials")
        self._target_sr = state.get("_target_sr", SAMPLE_RATE)
        self._client = None

    @property
    def client(self):
        if self._credentials is None:
            return None
        if self._client is None:
            import boto3

            self._client = boto3.client(
                "s3",
                endpoint_url=self._credentials.endpoint_url,
                aws_access_key_id=self._credentials.access_key,
                aws_secret_access_key=self._credentials.secret_key,
            )
        return self._client

    def _load_from_s3(self, audio_uri: str) -> Tuple[torch.Tensor, int]:
        bucket, key = parse_s3_uri(audio_uri)
        response = self.client.get_object(Bucket=bucket, Key=key)
        body = response["Body"].read()
        waveform, sr = torchaudio.load(io.BytesIO(body))
        return waveform, sr

    def _load_from_local(self, path: str) -> Tuple[torch.Tensor, int]:
        waveform, sr = torchaudio.load(path)
        return waveform, sr

    def load_waveform(self, audio_uri: str) -> Tuple[torch.Tensor, int]:
        if audio_uri.startswith("s3://"):
            if self.client is None:
                raise RuntimeError("S3 credentials are required to fetch audio from MinIO/S3.")
            waveform, sr = self._load_from_s3(audio_uri)
        else:
            waveform, sr = self._load_from_local(audio_uri)

        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self._target_sr:
            waveform = TAF.resample(waveform, sr, self._target_sr)
            sr = self._target_sr
        return waveform.squeeze(0), sr

    def extract_features(self, audio_uri: str) -> np.ndarray:
        waveform, _ = self.load_waveform(audio_uri)
        waveform = waveform.to(torch.float32)
        mel = log_mel_spectrogram(waveform)
        return mel.cpu().numpy().astype(np.float32)
