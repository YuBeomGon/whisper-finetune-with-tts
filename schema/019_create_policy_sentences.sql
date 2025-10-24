-- 텍스트 전용 정책/약관 라인 저장 테이블 (오디오 파이프라인 호환 컬럼 포함)
CREATE TABLE IF NOT EXISTS policy_sentences (
    generated_id        BIGSERIAL PRIMARY KEY,

    -- 출처/추적
    source_file         TEXT NOT NULL,
    source_page         INT,
    source_line_no      INT,
    original_line       TEXT,

    -- 분절 정보
    is_segmented        BOOLEAN NOT NULL DEFAULT FALSE,
    segment_index       INT NOT NULL DEFAULT 0,

    -- 본문 (중복 제거는 content 기준)
    content             TEXT UNIQUE,
    pron_text           TEXT,

    -- 파이프라인 관리/검증 (향후 오디오 전환 호환)
    status              TEXT NOT NULL DEFAULT 'pending_tts',
    verification_status TEXT NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('unverified','approved','rejected')),

    -- 기타
    length_chars        INT,
    model_name          TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_policy_sentences_status ON policy_sentences(status);
CREATE INDEX IF NOT EXISTS idx_policy_sentences_verif ON policy_sentences(verification_status);

COMMENT ON TABLE policy_sentences IS '약관 라인 기반 텍스트(LLM 분할/정규화 결과) - 텍스트 전용';

