-- 최종적으로 모델 학습에 사용될, 모든 품질 검증을 통과한 데이터 테이블
CREATE TABLE train_utterances (
    utt_id          BIGSERIAL PRIMARY KEY,
    
    -- === 생성 이력 (Traceability) ===
    source_table    TEXT NOT NULL, -- 'generated_texts' or 'contextual_generated_texts'
    source_id       BIGINT NOT NULL,

    -- === 텍스트 정보 (4-Step) ===
    -- 1. LLM이 생성한 원본 텍스트
    original_text   TEXT NOT NULL,
    -- 2. TTS 입력용으로 정규화된 텍스트
    normalized_text TEXT NOT NULL,
    -- 3. 생성된 음성을 STT한 결과 (CER 계산용)
    stt_result_text TEXT,
    -- 4. STT 결과 (타임스탬프 등 상세 정보 포함)
    stt_result_aligned TEXT,

    -- === 오디오 정보 ===
    audio_uri       TEXT NOT NULL UNIQUE,
    duration_sec    REAL CHECK (duration_sec > 0),
    sample_rate     INT DEFAULT 16000,
    
    -- === 발화 메타 정보 ===
    speaker_id      TEXT,
    modality        TEXT NOT NULL DEFAULT 'tts',

    -- === 품질(QC) 정보 ===
    cer             REAL, -- normalized_text와 stt_result_text 간의 최종 CER
    lufs            REAL,
    clip_ratio      REAL,
    
    -- === TTS 메타 정보 ===
    tts_engine      TEXT,
    tts_params      JSONB,
    
    -- === 운영 메타 정보 ===
    batch           TEXT,
    
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_table, source_id)
);

COMMENT ON TABLE train_utterances IS '모든 QC를 통과한 최종 학습용 데이터셋';
COMMENT ON COLUMN train_utterances.original_text IS 'LLM이 생성한 원본 문장 (사람 가독성용)';
COMMENT ON COLUMN train_utterances.normalized_text IS 'TTS에 실제 입력된, 정규화된 텍스트 (CER 기준)';
COMMENT ON COLUMN train_utterances.stt_result_text IS '생성된 음성을 STT한 결과 텍스트 (CER 비교 대상)';
COMMENT ON COLUMN train_utterances.stt_result_aligned IS '타임스탬프가 포함된 STT 결과 (상세 분석용)';