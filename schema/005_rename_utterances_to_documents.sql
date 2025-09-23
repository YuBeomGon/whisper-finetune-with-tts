-- utterances 테이블의 이름과 역할을 documents로 변경
ALTER TABLE utterances RENAME TO documents;

-- 관련 시퀀스 및 컬럼 이름도 일관성 있게 변경
ALTER SEQUENCE utterances_utterance_id_seq RENAME TO documents_document_id_seq;
ALTER TABLE documents RENAME COLUMN utterance_id TO document_id;