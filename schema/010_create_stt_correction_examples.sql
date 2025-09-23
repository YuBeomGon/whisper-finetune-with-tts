-- LLM이 전체 문맥을 보고 찾아낸 STT 오류/교정 예제를 저장하는 테이블
CREATE TABLE stt_correction_examples (
    example_id              BIGSERIAL PRIMARY KEY,
    -- 분석 대상 원본 녹취록 파일 이름
    source_file             TEXT NOT NULL,
    -- 오류가 발생한 문장의 시작 타임스탬프
    timestamp               TEXT,
    -- 오류가 포함된 전체 문장
    original_sentence       TEXT,
    -- STT가 잘못 인식한 원본 단어/구절
    misrecognized_term      TEXT NOT NULL,
    -- LLM이 문맥에 맞게 교정한 단어/구절
    corrected_term          TEXT NOT NULL,

    -- === 검증 및 관리용 컬럼 (선택사항이지만 강력 추천) ===
    -- 사람이 직접 보고 이 교정이 맞는지 확인했는지 여부
    is_verified             BOOLEAN DEFAULT FALSE,
    -- 검토자의 메모
    notes                   TEXT,
    
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- 동일 파일, 동일 시간에 대한 중복 입력을 방지
    UNIQUE (source_file, timestamp, misrecognized_term)
);

COMMENT ON TABLE stt_correction_examples IS 'Full-context LLM 분석을 통해 수집한 STT 오류 교정 예제';