-- keywords 테이블에 각 키워드의 출현 빈도를 저장할 frequency 컬럼 추가
ALTER TABLE keywords
ADD COLUMN frequency INT NOT NULL DEFAULT 0;

COMMENT ON COLUMN keywords.frequency IS '전체 공식 스크립트(documents)에서 해당 키워드가 등장한 횟수';