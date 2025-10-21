CREATE TABLE transcript_segments (
    segment_id      BIGSERIAL PRIMARY KEY,
    source_file     TEXT NOT NULL,
    start_sec       NUMERIC(9, 3) NOT NULL,
    end_sec         NUMERIC(9, 3) NOT NULL,
    -- 실제 전사된 텍스트
    content       TEXT NOT NULL,
    -- 이 텍스트를 생성한 stt model 정보
    model_version   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_file, start_sec)
);

COMMENT ON TABLE transcript_segments IS 'STT 결과인 SRT 파일의 세그먼트별 데이터';
COMMENT ON COLUMN transcript_segments.source_file IS '원본 .srt 파일의 이름 (확장자 제외)';
COMMENT ON COLUMN transcript_segments.model_version IS '전사에 사용된 STT 모델 이름 (예: deepdml/faster-whisper-large-v3-turbo-ct2)';