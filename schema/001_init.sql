-- 001_init.sql
-- 프로젝트 초기 설정을 위한 audio_source 테이블 생성

CREATE TABLE audio_source (
    audio_id      BIGSERIAL PRIMARY KEY,
    speaker_id    TEXT NOT NULL,
    audio_uri     TEXT NOT NULL,
    duration_sec  REAL NOT NULL CHECK (duration_sec > 0),
    sample_rate   INT DEFAULT 16000,
    gender        TEXT CHECK (gender IN ('M', 'F', 'U')),
    locale        TEXT DEFAULT 'ko-KR',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE audio_source IS '음성 합성을 위한 레퍼런스 오디오 정보';