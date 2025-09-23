ALTER TABLE generated_texts
ADD COLUMN pron_text TEXT;

COMMENT ON COLUMN generated_texts.pron_text IS 'TTS가 사용할, 발음을 위해 정규화된 텍스트';