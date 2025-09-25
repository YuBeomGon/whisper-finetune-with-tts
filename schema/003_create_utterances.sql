-- -- 003_create_utterances.sql
-- -- 공식 스크립트, STT 결과 등 모든 텍스트 데이터를 저장할 테이블 생성

-- CREATE TABLE utterances (
--     utterance_id    BIGSERIAL PRIMARY KEY,
--     -- 어떤 원본 파일에서 추출했는지 출처를 명시 (예: '(전센터) AIG 생활지킴이보험....xlsx')
--     source_file     TEXT,
--     -- 텍스트의 출처 (공식 스크립트인지, STT 결과인지 등)
--     source_type     TEXT NOT NULL, -- 'official_script', 'stt_transcript'
--     -- 실제 텍스트 내용
--     content         TEXT,
--     -- 생성 시각
--     created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
-- );

-- COMMENT ON TABLE utterances IS '공식 스크립트, STT 결과 등 모든 종류의 발화(텍스트) 데이터';
-- COMMENT ON COLUMN utterances.source_file IS '텍스트의 원본 파일 이름';
-- COMMENT ON COLUMN utterances.source_type IS '텍스트의 종류 (official_script, stt_transcript 등)';