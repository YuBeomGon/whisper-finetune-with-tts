-- 002_add_audio_text.sql
-- audio_source 테이블에 STT 텍스트를 저장할 transcript 컬럼 추가

ALTER TABLE audio_source
ADD COLUMN transcript TEXT;

COMMENT ON COLUMN audio_source.transcript IS 'STT 결과 텍스트';