## Prefect 파이프라인 가이드

### 구성 개요
- config-driven wrappers: `dataops/flows/*`
- 구현부(DAG): `dataops/dag/*`
- 설정: `dataops/config/settings.py`, `dataops/config/pipelines/*.yaml`

### 주요 플로우
- Text Pipeline (wrapper): `dataops/flows/text/text_pipeline_flow.py`
  - 실행 순서: correction → keyword → contextual → verification
- Keyword Generation (legacy): `dataops/dag/keyword_text_generation_flow.py`
- Contextual Generation (legacy): `dataops/dag/contextual_text_generation_flow.py`
- Correction Generation (legacy): `dataops/dag/correction_text_generation_flow.py`
- Text Verification (legacy): `dataops/dag/text_verification_flow.py`
- Audio Pipeline (wrapper): `dataops/flows/audio/audio_processing_flow.py` → `dag.audio_processing_flow`

### Policy Sentences (one-off, text-only)
- 목적: 약관 라인 전수로 키워드 커버리지 보강 (오디오는 보류)
- 스크립트: `python -m dataops.scripts.23_build_policy_sentences [--limit-files N] [--max-lines M] [--batch-size 500] [--dry-run]`
- 프롬프트: `prompts/policy_line_normalization.yaml` (LLM 분절 + pron_text 생성)
- 스키마: `schema/019_create_policy_sentences.sql`
- 흐름: official_scripts/*.txt → (15자 이상 라인) → LLM 분절 및 content/pron_text → exact content 중복 제거 → `policy_sentences`

### 입력/출력 및 상태 전이
- 입력 테이블
  - documents → 텍스트 생성의 소스(공식 스크립트)
  - keywords, style_examples → 키워드/스타일 컨텍스트
  - stt_error_types → 교정 생성의 소스
- 출력 테이블
  - generated_texts, contextual_generated_texts, corrected_generated_texts
  - train_utterances (오디오 파이프라인 성공 시)
- 상태 전이(텍스트 원본 테이블)
  - pending_tts → processing_tts → completed | failed_qc | failed_save

### 락/재시도 전략
- `FOR UPDATE SKIP LOCKED`로 미니배치 잠금 (경합 시 중복 처리 방지)
- 텍스트 생성·검증: Prefect task 재시도(지연 포함)
- 오디오 파이프라인: TTS/STT 실패 시 MAX_RETRIES 내부 루프

### 운영 팁
- vLLM 먼저 기동 후 텍스트 파이프라인 실행
- 오디오 파이프라인은 GPU당 1프로세스 권장, `run_tts_workers.sh`로 병렬화
- CER 임계치와 배치는 `settings.py`/`audio_processing.yaml`로 관리


