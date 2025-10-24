## Troubleshooting

### MinIO 연결/권한 문제
- 증상: 업로드/다운로드 실패, 버킷 미발견
- 조치: ENDPOINT/KEY 확인, 버킷 생성, 정책 점검, 네트워크/방화벽 확인

### vLLM 응답 JSON 파싱 실패
- 증상: 코드에서 JSONDecodeError, ```json 가드 펜스 포함 응답
- 조치: 가이드 스키마 사용(guided_json), 펜스 제거 로직 유지, 토큰 길이 확대

### CER이 0 혹은 비정상적으로 높음
- 증상: 합성 품질 편차, 정규화 미스매치
- 조치: pron_text 규칙 재검토, VAD 활성화, beam_size/temperature 조정, 스타일 예시 품질 개선

### Accelerate/NumPy 버전 충돌
- 증상: import 에러/런타임 에러
- 조치: `pip install "numpy<2"` 혹은 관련 라이브러리 재설치, `accelerate config` 재실행

### DB 락 경합/중복 처리
- 증상: 동일 레코드 중복 처리 시도
- 조치: `FOR UPDATE SKIP LOCKED`가 적용된 경로 사용, 배치 크기 조절, 워커 수 조정

### GPU 메모리 부족(OOM)
- 증상: vLLM/TTS/Whisper에서 OOM
- 조치: batch 축소, max_tokens 축소, bfloat16/양자화 활용, 프로세스 수 감소

### Whisper 타임스탬프 누락
- 증상: `stt_result_aligned`에 타임 토큰 없음
- 조치: `30_align_whisper_timestamps` 재실행(폴백 로직 내장), `--include-existing` 옵션 고려


