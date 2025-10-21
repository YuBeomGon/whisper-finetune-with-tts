from typing import List, Optional


class AudioProcessingConfig:
    def __init__(self, *, batch_size: int = 256, cer_threshold: float = 0.10, target_sr: int = 16000):
        self.batch_size = int(batch_size)
        self.cer_threshold = float(cer_threshold)
        self.target_sr = int(target_sr)


class TextGenerationConfig:
    def __init__(self, *, temperature: float = 0.8, max_tokens: int = 1024, batch_size: int = 200):
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.batch_size = int(batch_size)


class VerificationConfig:
    def __init__(self, *, temperature: float = 0.0, max_tokens: int = 5, batch_size: int = 200):
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.batch_size = int(batch_size)


