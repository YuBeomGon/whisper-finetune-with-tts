-- 최종적으로 모델 학습에 사용될, 모든 품질 검증을 통과한 데이터 테이블
CREATE TABLE train_utterances (
    utt_id          BIGSERIAL PRIMARY KEY,
    
    -- === 생성 이력 (Traceability) ===
    -- generated_texts 테이블과 연결하여 어떤 입력으로 생성되었는지 추적
    generated_text_id BIGINT REFERENCES generated_texts(generated_id),

    -- === 텍스트 정보 ===
    -- TTS에 입력된 정규화된 텍스트 (G2P 적용)
    text_norm       TEXT NOT NULL,
    -- Whisper 추론 결과 (타임스탬프 포함된 텍스트). CER 계산 및 분석용.
    align_text      TEXT,

    -- === 오디오 정보 ===
    -- MinIO에 저장된 최종 오디오 파일 경로
    audio_uri       TEXT NOT NULL UNIQUE,
    duration_sec    REAL CHECK (duration_sec > 0),
    sample_rate     INT DEFAULT 16000,
    
    -- === 발화 메타 정보 ===
    -- 원본 레퍼런스 음원의 화자 ID (필요 시 generated_texts -> utterances -> audio_source JOIN하여 가져옴)
    speaker_id      TEXT,
    modality        TEXT NOT NULL DEFAULT 'tts', -- 'tts', 'human' 등

    -- === 품질(QC) 및 언어 정보 ===
    -- 최종 생성된 음성의 품질 점수
    cer             REAL, -- Character Error Rate
    lufs            REAL, -- 음량 레벨
    clip_ratio      REAL, -- 소리가 깨지는 비율
    -- 기타 품질 점수...
    
    -- === TTS 메타 정보 ===
    tts_engine      TEXT, -- 예: 'CosyVoice'
    tts_params      JSONB, -- TTS 생성 시 사용한 파라미터 (목소리, 속도 등)
    
    -- === 운영 메타 정보 (실험 관리용) ===
    -- 어떤 실험/캠페인에서 생성되었는지 구분
    batch           TEXT,
    
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE train_utterances IS '모든 QC를 통과한 최종 학습용 데이터셋';
COMMENT ON COLUMN train_utterances.generated_text_id IS '생성 이력 추적을 위한 generated_texts.generated_id (FK)';
COMMENT ON COLUMN train_utterances.align_text IS 'CER 계산에 사용된 Whisper 추론 결과 (타임스탬프 포함)';
COMMENT ON COLUMN train_utterances.cer IS 'text_norm과 align_text 간의 최종 CER 점수';