-- LLM이 생성한 합성 텍스트 데이터와 생성 이력을 저장하는 테이블
CREATE TABLE generated_texts (
    generated_id            BIGSERIAL PRIMARY KEY,
    
    -- === 파이프라인 관리 ===
    -- 현재 데이터의 처리 상태 (대기열 관리용)
    status                  TEXT NOT NULL DEFAULT 'pending_tts', -- 'pending_tts', 'completed', 'failed_qc'
    -- QC 재시도 횟수
    retry_count             INT NOT NULL DEFAULT 0,

    -- === 생성 결과 및 이력 ===
    -- LLM이 생성한 최종 텍스트
    content                 TEXT,
    -- 문장 생성에 사용된 키워드 배열
    used_keywords           TEXT[],
    -- 스타일 참고를 위해 사용된 style_examples 테이블의 ID (FK)
    reference_example_id    BIGINT REFERENCES style_examples(example_id),
    -- 생성에 사용된 모델 이름
    model_name              TEXT,
    
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_generated_texts_status ON generated_texts(status);

COMMENT ON TABLE generated_texts IS 'LLM이 생성한 텍스트 후보군 및 처리 상태';
COMMENT ON COLUMN generated_texts.status IS '데이터 처리 파이프라인에서의 현재 상태';
COMMENT ON COLUMN generated_texts.used_keywords IS '문장 생성에 사용된 키워드 배열';
COMMENT ON COLUMN generated_texts.reference_example_id IS '스타일 참고를 위해 사용된 style_examples.example_id (FK)';