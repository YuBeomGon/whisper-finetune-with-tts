from enum import Enum


class VerificationStatus(str, Enum):
    UNVERIFIED = "unverified"
    APPROVED = "approved"
    REJECTED = "rejected"


class ProcessingStatus(str, Enum):
    PENDING_TTS = "pending_tts"
    PROCESSING_TTS = "processing_tts"
    COMPLETED = "completed"
    FAILED_QC = "failed_qc"
    FAILED_SAVE = "failed_save"


class Tables(str, Enum):
    GENERATED = "generated_texts"
    CONTEXTUAL = "contextual_generated_texts"
    TRAIN = "train_utterances"
    KEYWORDS = "keywords"
    DOCUMENTS = "documents"
    STYLE_EXAMPLES = "style_examples"


