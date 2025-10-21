-- STT 오류 유형 사전을 정의하는 테이블
CREATE TABLE stt_error_types (
    error_id       BIGSERIAL PRIMARY KEY,
    -- STT가 잘못 인식한 원본 단어/구절
    misrecognized_term  TEXT NOT NULL,
    -- 사람이 수정한 정답 단어/구절
    corrected_term      TEXT NOT NULL,

    -- 이 오류가 발견된 파일명 목록 (중복 없이)
    source_files        TEXT[],
    -- 이 오류가 발생한 예시 문장 목록
    context_sentences   TEXT[],
    -- 각 예시 문장의 시작 시간 (context_sentences와 1:1 매칭)
    context_timestamps  TEXT[],

    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- (오인식 단어, 교정 단어) 쌍은 시스템 전체에서 고유해야 함
    UNIQUE (misrecognized_term, corrected_term)
);
COMMENT ON TABLE stt_error_types IS 'STT 오류 유형의 마스터 사전 (Dimension)';