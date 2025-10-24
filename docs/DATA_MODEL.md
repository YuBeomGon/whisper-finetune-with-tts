## 데이터 모델 및 수명주기

### 핵심 테이블
- documents(source_file, source_type, content)
- keywords(keyword, frequency)
- style_examples(example_id, content, is_active)
- generated_texts(generated_id, content, pron_text, status, verification_status, used_keywords, reference_example_id, model_name)
- contextual_generated_texts(generated_id, source_document_id, source_context, content, pron_text, generation_type, status, verification_status, model_name)
- corrected_generated_texts(generated_id, source_error_id, source_sentence, content, pron_text, status, verification_status, model_name)
- policy_sentences(generated_id, source_file, source_page, source_line_no, original_line, is_segmented, segment_index, content UNIQUE, pron_text, status, verification_status, length_chars, model_name)
- transcript_segments(segment_id, source_file, start_sec, end_sec, content, model_version)
- stt_error_types(error_id, misrecognized_term, corrected_term, context_sentences[], source_files[], context_timestamps[])
- stt_evaluation_counts(eval_id, error_id, source_file, model_version, misrecognized_term, corrected_term, misrecognized_count, corrected_count)
- train_utterances(utt_id, source_table, source_id, original_text, normalized_text, stt_result_text, stt_result_aligned, audio_uri, duration_sec, sample_rate, speaker_id, modality, cer, lufs, clip_ratio, tts_engine, tts_params, batch)

### 관계 개요
- documents → (keyword/contextual) 생성의 소스
- (keywords, style_examples) → keyword 기반 생성의 조건
- stt_error_types → 교정 생성의 소스
- train_utterances ← (generated/contextual/corrected)_texts 합성 성공분 적재
- (text-only) policy_sentences: 현재 오디오 보류. 향후 전환 시 `source_table='policy_sentences'`로 편입 가능

### 상태 전이(텍스트 원본 테이블)
- 초기 상태: pending_tts
- 락 후 처리: processing_tts
- 결과: completed | failed_qc | failed_save

### 품질 지표
- CER: normalized_text vs STT 결과 비교로 계산, 임계치 이하만 train_utterances 편입
- verification_status: text_verification 플로우에서 approved/rejected


