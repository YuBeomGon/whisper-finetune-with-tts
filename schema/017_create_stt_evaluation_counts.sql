-- 파일 및 모델별 키워드 인식 빈도를 분석하기 쉽게 비정규화한 테이블
CREATE TABLE stt_evaluation_counts (
    eval_id                 BIGSERIAL PRIMARY KEY,
    error_id                BIGINT NOT NULL REFERENCES stt_error_types(error_id),
    
    -- === 분석 기준 (Dimension) ===
    source_file             TEXT NOT NULL,
    model_version           TEXT NOT NULL,
    
    -- === 키워드 정보 (Denormalized) ===
    -- stt_error_dictionary의 내용을 중복 저장하여 가독성 확보
    misrecognized_term      TEXT NOT NULL,
    corrected_term          TEXT NOT NULL,
    
    -- === 측정치 (Fact) ===
    -- 해당 파일에서 'misrecognized_term'이 등장한 횟수
    misrecognized_count     INT NOT NULL DEFAULT 0,
    -- 해당 파일에서 'corrected_term'이 등장한 횟수
    corrected_count         INT NOT NULL DEFAULT 0,
    
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- 동일 모델, 동일 파일, 동일 키워드 쌍에 대한 분석은 중복될 수 없음
    UNIQUE (source_file, model_version, error_id)
);

COMMENT ON TABLE stt_evaluation_counts IS '모델/파일별 키워드 인식 빈도 통계 (분석용)';