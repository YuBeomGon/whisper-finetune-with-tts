# dataops/dag/audio_processing_flow.py
"""
[Prefect Flow] 음성 합성 및 검증 파이프라인 (오케스트레이터 + 배치 처리)

- Orchestrator Flow: 모든 데이터를 처리할 때까지 Batch Flow를 반복 호출
- Batch Flow: 한 묶음의 데이터를 fetch -> process -> save 처리
"""
import os
import io
import re
import sys
import json
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple

# --- 필수 라이브러리 임포트 ---
import pandas as pd
import torch
import torchaudio
import torchaudio.functional as TAF
import boto3
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from prefect import task, flow
from prefect.cache_policies import NO_CACHE

# --- 외부 모델 라이브러리 임포트 ---
try:
    HERE = Path(__file__).resolve().parent
    CV_ROOT = HERE.parent.parent / "CosyVoice"
    if CV_ROOT.exists():
        sys.path.insert(0, str(CV_ROOT))
    from cosyvoice.cli.cosyvoice import CosyVoice2
except ImportError:
    print("CosyVoice를 찾을 수 없습니다. 프로젝트 폴더 구조를 확인해주세요.")
    CosyVoice2 = None
    
from faster_whisper import WhisperModel
from jiwer import cer as cer_metric

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env"
load_dotenv(dotenv_path=dotenv_path)

MINIO_ENDPOINT_URL = os.getenv("MINIO_ENDPOINT_URL")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET_AUDIO_SOURCE = "audio_source"
MINIO_BUCKET_TRAIN = "asr-lake"
DATABASE_URL = os.getenv("DATABASE_URL")

TARGET_SR = 16000
CER_THRESHOLD = 0.10
MAX_RETRIES = 3

# --- Global Singleton Loaders ---
_MODELS_AND_REFS = None
_S3_CLIENT = None

_PUNCT_REGEX = re.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~“”‘’…—–·ㆍ、。，．：；（）【】［］｛｝「」『』〈〉《》！？]""")

# --- 헬퍼 함수 ---
def get_models_and_refs() -> Dict[str, Any]:
    global _MODELS_AND_REFS
    if _MODELS_AND_REFS is None:
        print("INFO: 모델 및 레퍼런스 초기 로딩...")

        # ⛳ device는 __init__에 넘기지 말 것!
        # 모델 디렉터리도 실제 보유한 체크포인트 이름으로 맞추세요(예: CosyVoice2-0.5B)
        model_dir = "CosyVoice/pretrained_models/CosyVoice2-0.5B"

        cosyvoice = CosyVoice2(
            model_dir,
            load_jit=False, load_trt=False, load_vllm=False,
            # fp16 사용 여부는 환경에 맞게
            fp16=True
        )
        # 여기서 디바이스 설정
        # CUDA_VISIBLE_DEVICES=4 로 실행했다면 torch가 보는 장치 0이 곧 물리 4번
        cosyvoice.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        whisper = WhisperModel(
            "deepdml/faster-whisper-large-v3-turbo-ct2",
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type="float16"
        )

        engine = create_engine(DATABASE_URL)
        df = pd.read_sql("SELECT speaker_id, audio_uri, transcript FROM audio_source", engine)
        _MODELS_AND_REFS = {
            "cosyvoice": cosyvoice,
            "whisper": whisper,
            "references": df.to_dict("records"),
        }
        print("✅ 모델 및 레퍼런스 준비 완료.")
    return _MODELS_AND_REFS

def _cv_infer_zero_shot(cv, synth_text: str, prompt_text: str, prompt_speech_16k: torch.Tensor,
                        *, seed: int | None = None, text_frontend: bool | None = None) -> Tuple[torch.Tensor, int]:
    """
    CosyVoice2.inference_zero_shot의 버전 차이(제너레이터/스트리밍)를 흡수하는 래퍼.
    반환: (audio_tensor[1, T], sample_rate)
    """
    import inspect
    kwargs = {"stream": False}
    if text_frontend is not None:
        kwargs["text_frontend"] = text_frontend

    # seed 인자 지원 여부 점검
    try:
        sig = inspect.signature(cv.inference_zero_shot)
        if "seed" in sig.parameters and seed is not None:
            kwargs["seed"] = seed
    except Exception:
        pass

    gen = cv.inference_zero_shot(synth_text, prompt_text or "", prompt_speech_16k, **kwargs)

    # 제너레이터/이터러블에서 오디오 추출
    chunks: List[torch.Tensor] = []
    for out in gen:
        if isinstance(out, dict) and "tts_speech" in out:
            chunks.append(out["tts_speech"])                   # [1, T] 또는 [T]
        elif torch.is_tensor(out):                             # 일부 포크는 텐서만 내줌
            chunks.append(out.unsqueeze(0) if out.dim()==1 else out)

    if not chunks:
        raise RuntimeError("CosyVoice2 returned no audio chunks.")

    audio = torch.cat(chunks, dim=-1)                          # [1, T]
    sr = getattr(cv, "sample_rate", 16000)
    if sr != 16000:
        audio = TAF.resample(audio, sr, 16000)
        sr = 16000
    return audio, sr


def get_s3_client():
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client(
            "s3",
            endpoint_url=MINIO_ENDPOINT_URL,
            aws_access_key_id=MINIO_ACCESS_KEY,
            aws_secret_access_key=MINIO_SECRET_KEY,
        )
    return _S3_CLIENT

def normalize_light(s: str) -> str:
    s = s.strip()
    s = _PUNCT_REGEX.sub("", s)
    s = re.sub(r"\s+", " ", s)
    return s

def load_audio_from_minio(s3_client: Any, bucket: str, key: str) -> torch.Tensor:
    try:
        response = s3_client.get_object(Bucket=bucket, Key=key)
        buffer = io.BytesIO(response['Body'].read())
        wav, sr = torchaudio.load(buffer)
        if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
        if sr != TARGET_SR: wav = TAF.resample(wav, sr, TARGET_SR)
        return wav.to(torch.float32)
    except Exception as e:
        print(f"❌ MinIO 오디오 로딩 실패: s3://{bucket}/{key} - {e}")
        return None

# --- 💧 Tasks ---

# @task(name="Load Models and References", cache_policy=NO_CACHE)
# def load_models_and_refs_task(db_url: str) -> Dict[str, Any]:
#     print("INFO: 모델 및 레퍼런스 로딩 중...")
#     cosyvoice = CosyVoice2('CosyVoice/pretrained_models/CosyVoice-300M', device="cuda")
#     whisper = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cuda", compute_type="float16")
#     engine = create_engine(db_url)
#     df = pd.read_sql("SELECT speaker_id, audio_uri, transcript FROM audio_source", engine)
#     print("✅ 모델 및 레퍼런스 로드 완료.")
#     return { "cosyvoice": cosyvoice, "whisper": whisper, "references": df.to_dict('records') }

@task(name="Fetch Approved Texts", cache_policy=NO_CACHE)
def fetch_approved_texts_task(db_url: str, table_name: str, batch_size: int) -> List[Dict[str, Any]]:
    print(f"INFO: `{table_name}`에서 처리 대기 텍스트를 찾습니다...")
    engine = create_engine(db_url)
    pk_column = "generated_id"

    fetch_sql = (
        f"SELECT {pk_column} FROM {table_name} "
        "WHERE verification_status = 'approved' AND status = 'pending_tts' "
        f"LIMIT {batch_size} FOR UPDATE SKIP LOCKED"
    )
    update_sql = (
        f"UPDATE {table_name} SET status = 'processing_tts' "
        f"WHERE {pk_column} IN (SELECT {pk_column} FROM target_rows) "
        f"RETURNING {pk_column} as source_id, content, pron_text"
    )
    full_sql = f"WITH target_rows AS ({fetch_sql}) {update_sql}"

    try:
        with engine.connect() as connection:
            with connection.begin():
                df = pd.read_sql(full_sql, connection)  # 또는 connection.exec_driver_sql(full_sql)
        records = df.to_dict("records")
        if records:
            print(f"✅ {len(records)}개 텍스트를 'processing_tts'로 잠갔습니다.")
        return records
    except Exception as e:
        print(f"❌ DB 조회 중 오류 발생: {e}")
        return []

@task(name="Process One Audio Sample", retries=MAX_RETRIES-1, retry_delay_seconds=20)
def process_one_utterance_task(text_record: Dict[str, Any]) -> Dict[str, Any]:
    models_and_refs = get_models_and_refs()
    s3_client = get_s3_client()
    cosyvoice = models_and_refs["cosyvoice"]
    whisper = models_and_refs["whisper"]

    # 🔹 입력 레코드에서 필수 필드 추출
    source_id = text_record.get("source_id")
    pron_text = text_record.get("pron_text")

    # 🔹 레퍼런스 화자/오디오 선택 & 로드
    ref_speaker = random.choice(models_and_refs["references"])
    ref_key = ref_speaker["audio_uri"].split("/")[-1]
    ref_audio_tensor = load_audio_from_minio(s3_client, MINIO_BUCKET_AUDIO_SOURCE, ref_key)
    if ref_audio_tensor is None:
        return {"status": "failed_ref_load", **text_record}

    try:
        # 🔹 합성 (제너레이터 출력 모으기)
        seed = random.randint(0, 2**31 - 1)
        audio_tensor, sr = _cv_infer_zero_shot(
            cosyvoice,
            synth_text=pron_text,
            prompt_text=ref_speaker.get("transcript", "") or "",
            prompt_speech_16k=ref_audio_tensor,
            seed=seed,
            text_frontend=None  # 필요 시 False로 강제
        )

        # 🔹 Whisper STT (환경 호환: numpy float32 사용)
        audio_np = audio_tensor.squeeze(0).cpu().numpy()       # [T] float32
        segments, _ = whisper.transcribe(
            audio_np,
            beam_size=5,
            language="ko",
            vad_filter=True
        )
        stt_text = "".join([s.text for s in segments]).strip()

        # 🔹 QC: CER
        cer = cer_metric(normalize_light(pron_text), normalize_light(stt_text))

        # 🔹 직렬화(업로드용)
        audio_buffer = io.BytesIO()
        torchaudio.save(audio_buffer, audio_tensor, sr, format="flac")
        audio_buffer.seek(0)

        # 🔹 결과 반환
        num_samples = audio_tensor.shape[-1]
        if cer <= CER_THRESHOLD:
            return {
                "status": "completed",
                "audio_buffer": audio_buffer.getvalue(),
                "stt_text": stt_text,
                "cer": cer,
                "duration_sec": num_samples / sr,
                "speaker_id": ref_speaker["speaker_id"],
                **text_record,
            }
        else:
            return {
                "status": "failed_qc",
                "stt_text": stt_text,
                "cer": cer,
                **text_record,
            }

    except Exception as e:
        print(f"❌ ID {source_id}: 예외 발생 - {e}")
        return {"status": "failed_exception", **text_record}

@task(name="Save Final Assets Batch", cache_policy=NO_CACHE)
def save_assets_batch_task(results: List[Dict[str, Any]], db_url: str, source_table: str):
    if not results: return
    s3_client = get_s3_client()
    
    records_for_train_utterances = []
    records_for_status_update = []

    for res in results:
        status, source_id = res.get("status"), res.get("source_id")
        if status == "completed":
            try:
                audio_key = f"{source_table}/{source_id}_{res.get('speaker_id', 'unknown')}.flac"
                audio_uri = f"s3://{MINIO_BUCKET_TRAIN}/{audio_key}"
                s3_client.upload_fileobj(io.BytesIO(res.get("audio_buffer")), MINIO_BUCKET_TRAIN, audio_key)
                records_for_train_utterances.append({
                    "source_table": source_table, "source_id": source_id,
                    "original_text": res.get("content"), "normalized_text": res.get("pron_text"),
                    "stt_result_text": res.get("stt_text"), "audio_uri": audio_uri,
                    "duration_sec": res.get("duration_sec"), "speaker_id": res.get("speaker_id"), "cer": res.get("cer"),
                })
                records_for_status_update.append({'record_id': source_id, 'new_status': 'completed'})
            except Exception as e:
                print(f"❌ ID {source_id}: 저장 중 오류. 'failed_save' 처리. 에러: {e}")
                records_for_status_update.append({'record_id': source_id, 'new_status': 'failed_save'})
        else:
            records_for_status_update.append({'record_id': source_id, 'new_status': status})

    engine = create_engine(db_url)
    pk_column = "generated_id"
    try:
        with engine.connect() as connection:
            with connection.begin():
                if records_for_train_utterances:
                    pd.DataFrame(records_for_train_utterances).to_sql("train_utterances", con=connection, if_exists='append', index=False)
                if records_for_status_update:
                    stmt = text(f"UPDATE {source_table} SET status = :new_status WHERE {pk_column} = :record_id")
                    connection.execute(stmt, records_for_status_update)
        print(f"✅ DB Batch 작업 완료. ({len(records_for_train_utterances)}개 성공, {len(results)-len(records_for_train_utterances)}개 실패)")
    except Exception as e:
        print(f"❌ 최종 DB 작업 중 오류: {e}")

# --- 🌊 Flows ---

@flow(name="Audio Processing Batch")
def audio_processing_batch_flow(table_name: str, batch_size: int):
    """한 배치(batch)의 데이터를 처리하는 실무자 Flow."""
    pending_texts = fetch_approved_texts_task(DATABASE_URL, table_name, batch_size)
    if not pending_texts: return 0
    
    processed_results = process_one_utterance_task.map(pending_texts)
    save_assets_batch_task(processed_results, DATABASE_URL, table_name)
    return len(pending_texts)

@flow(name="Audio Pipeline Orchestrator")
def audio_pipeline_orchestrator(source_table: str, batch_size: int = 100):
    """'배치 처리 Flow'를 반복 호출하여 모든 데이터를 처리하는 지휘자 Flow."""
    print(f"🚀 Orchestrator 시작: `{source_table}`의 모든 데이터를 처리합니다.")
    
    total_processed = 0
    while True:
        processed_count = audio_processing_batch_flow(source_table, batch_size)
        total_processed += processed_count
        if processed_count < batch_size: break
    print(f"🏁 Orchestrator 종료. 총 {total_processed}개 처리 완료.")

if __name__ == "__main__":
    audio_pipeline_orchestrator(source_table="generated_texts")
    audio_pipeline_orchestrator(source_table="contextual_generated_texts")