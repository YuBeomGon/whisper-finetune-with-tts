-- 오류 교정 프롬프트를 통해 생성된 합성 텍스트 데이터를 저장하는 테이블
CREATE TABLE corrected_generated_texts (
    generated_id            BIGSERIAL PRIMARY KEY,
    
    -- === 생성 이력 (Traceability) ===
    -- 이 생성을 위해 참고한 오류의 ID (stt_error_dictionary와 연결)
    source_error_id         BIGINT REFERENCES stt_error_types(error_id),
    -- 생성의 기반이 된 원본 문장
    source_sentence         TEXT,

    -- === 생성 결과 ===
    -- LLM이 최종적으로 교정한 문장 (creative_text)
    content                 TEXT,
    -- 발음을 위해 정규화된 텍스트 (pronunciation_text)
    pron_text               TEXT,
    
    -- === 파이프라인 관리 ===
    -- 현재 데이터의 처리 상태 (대기열 관리용)
    status                  TEXT NOT NULL DEFAULT 'pending_tts',
    -- QC 재시도 횟수
    retry_count             INT NOT NULL DEFAULT 0,
    -- LLM/사람에 의한 텍스트 검증 상태
    verification_status     TEXT NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('unverified', 'approved', 'rejected')),
    
    -- === 기타 메타 정보 ===
    model_name              TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 파이프라인에서 상태를 기준으로 데이터를 조회하는 경우가 많으므로 인덱스 추가
CREATE INDEX idx_corrected_generated_texts_status ON corrected_generated_texts(status);
CREATE INDEX idx_corrected_generated_texts_verification_status ON corrected_generated_texts(verification_status);

-- 각 컬럼에 대한 설명 (코멘트)
COMMENT ON TABLE corrected_generated_texts IS '오류 교정(Correction)을 통해 생성된 고품질 합성 텍스트';
COMMENT ON COLUMN corrected_generated_texts.source_error_id IS '생성의 기반이 된 stt_error_dictionary.error_id (FK)';
COMMENT ON COLUMN corrected_generated_texts.source_sentence IS '생성의 기반이 된, 오류가 포함된 원본 문장';
COMMENT ON COLUMN corrected_generated_texts.status IS '음성 합성 파이프라인에서의 현재 처리 상태';
COMMENT ON COLUMN corrected_generated_texts.verification_status IS 'LLM 또는 사람에 의한 텍스트 검증 상태';