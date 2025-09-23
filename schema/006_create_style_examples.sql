-- schema/006_create_style_examples.sql

-- 문장 생성 시 LLM에게 제공할 스타일 예시 문장을 저장하는 테이블
CREATE TABLE style_examples (
    example_id    BIGSERIAL PRIMARY KEY,
    -- 스타일 예시 문장 내용 (중복 방지)
    content       TEXT NOT NULL UNIQUE,
    -- 사용 여부 플래그
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE style_examples IS 'LLM 텍스트 생성 시 프롬프트에 포함될 스타일 예시 문장';