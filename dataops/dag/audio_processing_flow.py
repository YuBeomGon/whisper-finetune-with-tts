# dataops/dag/audio_processing_flow.py
"""
[Prefect Flow] 음성 합성 및 검증 파이프라인 (단일 프로세스 / 단일 GPU 루프)

- 실행은 쉘에서 GPU별로 별도 프로세스를 띄운다:
  CUDA_VISIBLE_DEVICES=0 python -m dataops.dag.audio_processing_flow --table generated_texts --batch 256 --max-retries 3
  CUDA_VISIBLE_DEVICES=1 python -m dataops.dag.audio_processing_flow --table generated_texts --batch 256 --max-retries 3
  ...
- 각 프로세스는 자신의 GPU에 모델을 1회 로드하고,
  DB에서 FOR UPDATE SKIP LOCKED로 미니배치를 당겨와 순차 처리한다.
- 내부 멀티프로세싱/submit 없음 → cloudpickle/_thread.lock 이슈 근본 차단.
"""
from __future__ import annotations
import os
import io
import re
import sys
import json
import random
import tempfile
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# --- 최소 외부 임포트 (무거운 것들은 함수 내부에서 임포트) ---
import pandas as pd
import boto3
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from prefect import task, flow
from prefect.cache_policies import NO_CACHE


# --- CosyVoice 경로 주입 ---
try:
    HERE = Path(__file__).resolve().parent
    CV_ROOT = HERE.parent.parent / "CosyVoice"
    if CV_ROOT.exists():
        sys.path.insert(0, str(CV_ROOT))
    MATCHA_ROOT = CV_ROOT / "third_party" / "Matcha-TTS"
    if MATCHA_ROOT.exists():
        sys.path.insert(0, str(MATCHA_ROOT))
        if (MATCHA_ROOT / "src").exists():
            sys.path.insert(0, str(MATCHA_ROOT / "src"))
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
    except Exception:
        from cosyvoice.cli.cosyvoice2 import CosyVoice2
except Exception as e:
    print("CosyVoice 경로 주입/임포트 실패:", e)
    CosyVoice2 = None

# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env"
load_dotenv(dotenv_path=dotenv_path)

MINIO_ENDPOINT_URL   = os.getenv("MINIO_ENDPOINT_URL")
MINIO_ACCESS_KEY     = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY     = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET_NAME    = os.getenv("MINIO_BUCKET_NAME", "asr-lake")
MINIO_BUCKET_TRAIN   = os.getenv("MINIO_BUCKET_TRAIN", MINIO_BUCKET_NAME)
OUTPUT_PREFIX = os.getenv("OUTPUT_PREFIX", "aig")
OUTPUT_TZ = os.getenv("OUTPUT_TZ", "Asia/Seoul")

from datetime import datetime, timezone
import uuid
try:
    from zoneinfo import ZoneInfo
    _tz = ZoneInfo(OUTPUT_TZ)
except Exception:
    _tz = timezone.utc

MINIO_BUCKET_AUDIO_SOURCE = os.getenv("MINIO_BUCKET_AUDIO_SOURCE", MINIO_BUCKET_NAME)
AUDIO_SOURCE_PREFIX  = os.getenv("AUDIO_SOURCE_PREFIX", "audio_source/")

DATABASE_URL = os.getenv("DATABASE_URL")

TARGET_SR     = 16000
CER_THRESHOLD = float(os.getenv("CER_THRESHOLD", "0.10"))
MAX_RETRIES   = int(os.getenv("MAX_RETRIES", "3"))

# (대용량시에만) 메모리 대신 TMP 파일로 업로드
USE_TMP_FILES = os.getenv("USE_TMP_FILES", "0") == "1"

# --- 글로벌 싱글톤 핸들 ---
_MODELS_BY_DEVICE: dict[int, Dict[str, Any]] = {}
_S3_CLIENT = None

# --- 유틸 ---
_PUNCT_REGEX = re.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~“”‘’…—–·ㆍ、。，．：；（）【】［］｛｝「」『』〈〉《》！？]""")

def normalize_light(s: str) -> str:
    s = s.strip()
    s = _PUNCT_REGEX.sub("", s)
    s = re.sub(r"\s+", " ", s)
    return s

def parse_s3_uri(uri: str) -> Tuple[str, str]:
    """s3://bucket/key → (bucket, key)"""
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an s3 uri: {uri}")
    _, _, rest = uri.partition("s3://")
    bucket, _, key = rest.partition("/")
    return bucket, key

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

def load_audio_from_minio(s3_client: Any, bucket: str, key: str) -> Optional["torch.Tensor"]:
    """MinIO에서 오디오 로드 → mono, TARGET_SR 로 리샘플"""
    import io
    import torch
    import torchaudio
    import torchaudio.functional as TAF
    try:
        resp = s3_client.get_object(Bucket=bucket, Key=key)
        buf = io.BytesIO(resp["Body"].read())
        wav, sr = torchaudio.load(buf)        # (C, T)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != TARGET_SR:
            wav = TAF.resample(wav, sr, TARGET_SR)
        return wav.to(torch.float32)
    except Exception as e:
        print(f"❌ MinIO 오디오 로딩 실패: s3://{bucket}/{key} - {e}")
        return None

def _cv_infer_zero_shot(
    cv,
    synth_text: str,
    prompt_text: str,
    prompt_speech_16k: "torch.Tensor",
    *,
    seed: int | None = None,
    text_frontend: bool | None = None
) -> Tuple["torch.Tensor", int]:
    import inspect
    import torch
    import torchaudio.functional as TAF
    kwargs = {"stream": False}
    if text_frontend is not None:
        kwargs["text_frontend"] = text_frontend
    try:
        sig = inspect.signature(cv.inference_zero_shot)
        if "seed" in sig.parameters and seed is not None:
            kwargs["seed"] = seed
    except Exception:
        pass
    gen = cv.inference_zero_shot(synth_text, prompt_text or "", prompt_speech_16k, **kwargs)
    chunks: list["torch.Tensor"] = []
    for out in gen:
        if isinstance(out, dict) and "tts_speech" in out:
            chunks.append(out["tts_speech"])
        elif torch.is_tensor(out):
            chunks.append(out.unsqueeze(0) if out.dim() == 1 else out)
    if not chunks:
        raise RuntimeError("CosyVoice2 returned no audio chunks.")
    audio = torch.cat(chunks, dim=-1)
    sr = getattr(cv, "sample_rate", 16000)
    if sr != 16000:
        audio = TAF.resample(audio, sr, 16000)
        sr = 16000
    return audio, sr

def get_models_and_refs(device_index: int = 0) -> Dict[str, Any]:
    """이 프로세스(=보이는 GPU 1개)용 모델/리소스 싱글톤 로드"""
    import torch
    import torchaudio
    import torchaudio.functional as TAF
    from faster_whisper import WhisperModel
    global _MODELS_BY_DEVICE
    if device_index in _MODELS_BY_DEVICE:
        return _MODELS_BY_DEVICE[device_index]
    if CosyVoice2 is None:
        raise RuntimeError("CosyVoice2 모듈을 찾을 수 없습니다.")
    # CUDA_VISIBLE_DEVICES=K 로 1개만 보이므로, 인덱스는 항상 0
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        device_str = "cuda:0"
    else:
        device_str = "cpu"
    model_dir = os.path.join(CV_ROOT, "pretrained_models", "CosyVoice2-0.5B")
    cv = CosyVoice2(model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=True)
    try:
        cv.device = device_str
    except Exception:
        pass
    whisper = WhisperModel(
        os.getenv("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2"),
        device="cuda" if device_str.startswith("cuda") else "cpu",
        device_index=0 if device_str.startswith("cuda") else 0,
        compute_type="float16" if device_str.startswith("cuda") else "int8",
    )
    engine = create_engine(DATABASE_URL)
    df = pd.read_sql("SELECT speaker_id, audio_uri, transcript FROM audio_source", engine)
    _MODELS_BY_DEVICE[device_index] = {
        "cosyvoice": cv,
        "whisper": whisper,
        "references": df.to_dict("records"),
        "torchaudio": torchaudio,
        "TAF": TAF,
        "torch": torch,
    }
    return _MODELS_BY_DEVICE[device_index]

# -------------------- Tasks (단일 프로세스용) --------------------
@task(cache_policy=NO_CACHE)
def fetch_approved_texts_task(db_url: str, table_name: str, batch_size: int) -> List[Dict[str, Any]]:
    """미니배치 잠금 → processing_tts 전환 → 레코드 반환"""
    print(f"INFO: `{table_name}`에서 처리 대기 텍스트를 잠급니다...")
    engine = create_engine(db_url)
    pk_column = "generated_id"
    fetch_sql = f"""
    WITH target_rows AS ( 
    SELECT {pk_column}
    FROM {table_name}
    WHERE verification_status='approved' AND status='pending_tts'
    ORDER BY {pk_column}
    LIMIT {batch_size}
    FOR UPDATE SKIP LOCKED
    )
    UPDATE {table_name} t
    SET status='processing_tts'
    FROM target_rows tr
    WHERE t.{pk_column} = tr.{pk_column}
    RETURNING t.{pk_column} AS source_id, t.content, t.pron_text
    """
    try:
        with engine.connect() as conn:
            with conn.begin():
                df = pd.read_sql(fetch_sql, conn)
        recs = df.to_dict("records")
        if recs:
            print(f"✅ {len(recs)}개 텍스트를 'processing_tts'로 잠금/획득 완료.")
        return recs
    except Exception as e:
        print(f"❌ DB 조회/락 중 오류: {e}")
        return []

@task(retries=0)
def process_one_utterance_task(text_record: Dict[str, Any]) -> Dict[str, Any]:
    """단일 레코드 처리 + 내부 재시도(MAX_RETRIES)"""
    md = get_models_and_refs(0)  # CUDA_VISIBLE_DEVICES=K → 항상 0
    torch      = md["torch"]
    torchaudio = md["torchaudio"]
    cv         = md["cosyvoice"]
    whisper    = md["whisper"]
    from jiwer import cer as cer_metric

    source_id = text_record.get("source_id")
    base_text = text_record.get("pron_text") or text_record.get("content") or ""

    # 참조 샘플 선택/로드 helper
    s3_client = get_s3_client()
    def _sample_ref(prev_sid: Optional[Any]) -> Tuple[Optional["torch.Tensor"], Optional[Any]]:
        # 재현 가능성을 위해 source_id 기반 시드
        rnd = random.Random(0xA1C3 ^ int(source_id) ^ random.randint(0, 2**31-1))
        for _ in range(10):
            ref = rnd.choice(md["references"])
            if prev_sid is None or ref["speaker_id"] != prev_sid:
                ref_uri = ref["audio_uri"]
                try:
                    if isinstance(ref_uri, str) and ref_uri.startswith("s3://"):
                        b, k = parse_s3_uri(ref_uri)
                    else:
                        fname = str(ref_uri).split("/")[-1]
                        b, k = MINIO_BUCKET_AUDIO_SOURCE, f"{AUDIO_SOURCE_PREFIX}{fname}"
                except Exception:
                    fname = str(ref_uri).split("/")[-1]
                    b, k = MINIO_BUCKET_AUDIO_SOURCE, f"{AUDIO_SOURCE_PREFIX}{fname}"
                wav = load_audio_from_minio(s3_client, b, k)
                if wav is not None:
                    return wav, ref
        return None, None

    last_err: Optional[str] = None
    last_stt: Optional[str] = None
    last_cer: Optional[float] = None
    prev_spk: Optional[Any] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # TTS 입력용 텍스트 / CER 비교용 텍스트 분리
            tts_text = base_text                          # pron_text 또는 content (위에서 base_text 정의)
            gt_text  = text_record.get("content") or ""   # ← CER은 반드시 원문 content 기준

            ref_audio, ref = _sample_ref(prev_spk)
            if ref_audio is None or ref is None:
                last_err = "failed_ref_load"
                raise RuntimeError("reference load failed")

            seed = random.randint(0, 2**31 - 1)
            audio_tensor, sr = _cv_infer_zero_shot(
                cv,
                synth_text=tts_text,
                prompt_text=ref.get("transcript", "") or "",
                prompt_speech_16k=ref_audio,
                seed=seed,
                text_frontend=None
            )
            # STT
            audio_np = audio_tensor.squeeze(0).cpu().numpy()
            segments, _ = whisper.transcribe(audio_np, beam_size=5, language="ko", vad_filter=True)
            stt_text = "".join([s.text for s in segments]).strip()
            stt_aligned = [{"start": float(s.start), "end": float(s.end), "text": s.text} for s in segments]

            # CER (원문 content 기준)
            cer = cer_metric(normalize_light(gt_text), normalize_light(stt_text))
            last_stt, last_cer = stt_text, cer
            duration_sec = float(audio_tensor.shape[-1]) / float(sr)
            
            if cer <= CER_THRESHOLD:
                # 업로드 페이로드 준비
                if USE_TMP_FILES:
                    tmp_dir = Path(tempfile.gettempdir()) / "tts_tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    sid = Path(str(source_id)).stem
                    out_path = tmp_dir / f"{sid}_{ref['speaker_id']}.flac"
                    torchaudio.save(str(out_path), audio_tensor, sr, format="flac")
                    payload = {"tmp_path": str(out_path)}
                else:
                    buf = io.BytesIO()
                    torchaudio.save(buf, audio_tensor, sr, format="flac")
                    buf.seek(0)
                    payload = {"audio_buffer": buf.getvalue()}

                return {
                    "status": "completed",
                    "stt_text": stt_text,
                    "stt_aligned_json": stt_aligned,
                    "cer": cer,
                    "duration_sec": duration_sec,
                    "sample_rate": sr,
                    "speaker_id": ref["speaker_id"],     # ← 오타 수정
                    **payload,
                    **text_record,                      # ← 원본 필드 동봉 (content/pron_text 등)
                }

            # 다음 시도 준비(화자 바꿈)
            prev_spk = ref["speaker_id"]
            last_err = "failed_qc"
        except Exception as e:
            last_err = f"failed_exception: {e}"

    # 모든 시도 실패
    out = {"status": "failed_qc", **text_record}
    if last_stt is not None:
        out["stt_text"] = last_stt
    if last_cer is not None:
        out["cer"] = last_cer
    if last_err:
        out["error"] = last_err
    return out

@task(name="Save Final Assets Batch", cache_policy=NO_CACHE)
def save_assets_batch_task(results: List[Dict[str, Any]], db_url: str, source_table: str):
    """
    성공분만 S3 업로드 + train_utterances 테이블 INSERT (스키마 정합).
    (source_table, source_id) 유니크 충돌은 무시(Do Nothing).
    """
    if not results:
        return

    s3_client = get_s3_client()
    ok_rows: List[Dict[str, Any]] = []
    status_rows: List[Dict[str, Any]] = []

    # 타임존 준비
    _tz = ZoneInfo(OUTPUT_TZ) if ZoneInfo else timezone.utc

    for r in results:
        status = r.get("status")
        source_id = r.get("source_id")

        if status == "completed":
            try:
                # ---- S3 키 생성 규칙 ----
                sid = Path(str(source_id)).stem
                spk = str(r.get("speaker_id", "unknown"))
                now = datetime.now(_tz)
                date_path = now.strftime("%Y/%m/%d")     # YYYY/MM/DD
                ts = now.strftime("%Y%m%dT%H%M%S")       # 20250925T190512
                rand = uuid.uuid4().hex[:8]

                audio_key = f"{OUTPUT_PREFIX}/{source_table}/{date_path}/sid={sid}_spk={spk}_ts={ts}_{rand}.flac"
                audio_uri = f"s3://{MINIO_BUCKET_TRAIN}/{audio_key}"

                # ---- 업로드 ----
                if USE_TMP_FILES and r.get("tmp_path"):
                    with open(r["tmp_path"], "rb") as f:
                        s3_client.upload_fileobj(f, MINIO_BUCKET_TRAIN, audio_key)
                else:
                    s3_client.upload_fileobj(io.BytesIO(r.get("audio_buffer")), MINIO_BUCKET_TRAIN, audio_key)

                # ---- DB 행 구성 (train_utterances 스키마 정합) ----
                row = {
                    "source_table": source_table,
                    "source_id": source_id,

                    "original_text": r.get("content"),
                    "normalized_text": r.get("pron_text") or r.get("content"),
                    "stt_result_text": r.get("stt_text"),
                    "stt_result_aligned": json.dumps(r.get("stt_aligned_json")) if r.get("stt_aligned_json") else None,

                    "audio_uri": audio_uri,
                    "duration_sec": r.get("duration_sec"),
                    "sample_rate": int(r.get("sample_rate") or 16000),

                    "speaker_id": r.get("speaker_id"),
                    "modality": "tts",

                    "cer": r.get("cer"),
                    "lufs": r.get("lufs"),
                    "clip_ratio": r.get("clip_ratio"),

                    "tts_engine": "CosyVoice2-0.5B",
                    "tts_params": json.dumps({
                        "whisper_model": os.getenv("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2"),
                        "bucket": MINIO_BUCKET_TRAIN,
                        "key": audio_key
                    }),

                    "batch": now.strftime("%Y%m%d"),  # 운영 배치 라벨(예: 날짜)
                }
                ok_rows.append(row)
                status_rows.append({"record_id": source_id, "new_status": "completed"})

            except Exception as e:
                print(f"❌ ID {source_id}: 업로드 실패 → 'failed_save' 전환. 에러: {e}")
                status_rows.append({"record_id": source_id, "new_status": "failed_save"})

        else:
            status_rows.append({"record_id": source_id, "new_status": status})

    # ---- DB 커밋 ----
    from sqlalchemy import Table, MetaData
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    engine = create_engine(db_url)
    pk_column = "generated_id"

    try:
        with engine.begin() as conn:
            # 1) train_utterances upsert (성공분만)
            if ok_rows:
                md = MetaData()
                tu = Table("train_utterances", md, autoload_with=conn)
                stmt = pg_insert(tu).values(ok_rows)
                # (source_table, source_id) 유니크 충돌 시 무시
                stmt = stmt.on_conflict_do_nothing(index_elements=["source_table", "source_id"])
                conn.execute(stmt)

            # 2) 원본 테이블 상태 업데이트
            if status_rows:
                upd = text(f"UPDATE {source_table} SET status = :new_status WHERE {pk_column} = :record_id")
                conn.execute(upd, status_rows)

        print(f"✅ DB Batch 커밋 완료. (성공 {len(ok_rows)}건 / 실패 {len(results) - len(ok_rows)}건)")
    finally:
        # TMP 파일 제거
        if USE_TMP_FILES:
            for r in results:
                p = r.get("tmp_path")
                if p and Path(p).exists():
                    try:
                        Path(p).unlink()
                    except Exception:
                        pass

# -------------------- Single-Process Flow --------------------
@flow(name="Audio Processing Batch (single proc)")
def audio_processing_batch_flow(table_name: str, batch_size: int) -> int:
    """이 프로세스가 볼 수 있는 GPU(=CUDA_VISIBLE_DEVICES로 고정)에서 단일 루프로 배치를 처리"""
    pending = fetch_approved_texts_task(DATABASE_URL, table_name, batch_size)
    if not pending:
        return 0
    # 레코드 순차 처리 (내부에서 모델 싱글톤 사용)
    results: List[Dict[str, Any]] = []
    for rec in pending:
        results.append(process_one_utterance_task.fn(rec))
    save_assets_batch_task(results, DATABASE_URL, table_name)
    return len(pending)

@flow(name="Audio Pipeline Orchestrator (single proc)")
def audio_pipeline_orchestrator(source_table: str, batch_size: int = 100, n_runs: int = 999999):
    """더 이상 잠글 것이 없을 때까지 반복"""
    print(f"🚀 Orchestrator 시작: `{source_table}`")
    total = 0
    count = 0
    while True:
        n = audio_processing_batch_flow(source_table, batch_size)
        total += n
        count += 1
        if n == 0 or count >= n_runs:
            break
    print(f"🏁 Orchestrator 종료. 총 {total}건 처리.")

# -------------------- Entrypoint --------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", nargs="+", default=["generated_texts"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--n-runs", type=int, default=2)
    args = parser.parse_args()

    # 환경 재설정(옵션)
    os.environ["MAX_RETRIES"] = str(args.max_retries)

    # CUDA_VISIBLE_DEVICES=K 로 1개만 보이므로 torch 내부 인덱스는 항상 0
    # (get_models_and_refs() 에서 set_device(0) 처리)

    for tbl in args.table:
        audio_pipeline_orchestrator(source_table=tbl, batch_size=args.batch, n_runs=args.n_runs)
