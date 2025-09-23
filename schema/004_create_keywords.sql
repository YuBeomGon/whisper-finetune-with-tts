-- schema/004_create_keywords.sql

-- 공식 스크립트에서 추출한 고유 키워드(Golden Dictionary)를 저장할 테이블
CREATE TABLE keywords (
    keyword_id    BIGSERIAL PRIMARY KEY,
    -- 키워드 텍스트 (중복을 허용하지 않음)
    keyword       TEXT NOT NULL UNIQUE,
    -- 생성 시각
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE keywords IS '공식 스크립트에서 추출한 핵심 키워드 사전';