-- 스크립트 문맥 기반으로 생성된 합성 텍스트 데이터를 저장하는 테이블
CREATE TABLE contextual_generated_texts (
    generated_id            BIGSERIAL PRIMARY KEY,
    
    -- === 생성 이력 (Traceability) ===
    -- 원본 스크립트 문서 ID (documents 테이블과 연결)
    source_document_id      BIGINT REFERENCES documents(document_id),
    -- 생성의 기반이 된 원본 스크립트의 5라인 청크
    source_context          TEXT,

    -- === 생성 결과 ===
    -- LLM이 생성한 최종 텍스트
    content                 TEXT,
    -- 발음을 위해 정규화된 텍스트
    pron_text               TEXT,
    -- 생성된 문장의 유형
    generation_type         TEXT, -- 'verbatim', 'paraphrase', 'summary' 등

    -- === 파이프라인 관리 (추가된 부분) ===
    -- 현재 데이터의 처리 상태 (대기열 관리용)
    status                  TEXT NOT NULL DEFAULT 'pending_tts',
    -- QC 재시도 횟수
    retry_count             INT NOT NULL DEFAULT 0,
    
    -- === 기타 메타 정보 ===
    model_name              TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_contextual_generated_texts_status ON contextual_generated_texts(status);

COMMENT ON TABLE contextual_generated_texts IS '스크립트 문맥 기반으로 LLM이 생성한 합성 텍스트';
COMMENT ON COLUMN contextual_generated_texts.source_document_id IS '원본 스크립트 문서의 ID (documents.document_id)';
COMMENT ON COLUMN contextual_generated_texts.source_context IS '생성의 기반이 된 5라인 분량의 원본 텍스트';
COMMENT ON COLUMN contextual_generated_texts.generation_type IS '생성된 텍스트의 종류 (원문, 의역, 요약 등)';
COMMENT ON COLUMN contextual_generated_texts.status IS '음성 합성 파이프라인에서의 현재 처리 상태';