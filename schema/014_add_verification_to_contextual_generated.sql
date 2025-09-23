ALTER TABLE contextual_generated_texts
ADD COLUMN verification_status TEXT NOT NULL 
CHECK (verification_status IN ('unverified', 'approved', 'rejected')) 
DEFAULT 'unverified';

COMMENT ON COLUMN contextual_generated_texts.verification_status IS '사람에 의한 텍스트 검증 상태';