# dataops/dag/audio_processing_flow.py
"""
[Prefect Flow] 음성 합성 및 검증 파이프라인 (오케스트레이터 + 배치 처리, GPU 가변)

- Orchestrator Flow: 배치 단위로 GPU 개수만큼 샤드 분할 → 각 GPU 전용 프로세스가 순차 처리
- Batch Flow: 한 묶음의 데이터를 fetch -> (GPU shards 병렬) process -> save(성공분 일괄 커밋)
"""
from __future__ import annotations
import os
import io
import re
import sys
import json
import random
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# --- 필수 라이브러리 임포트 ---
import pandas as pd
import torchaudio.functional as TAF
import boto3
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from prefect import task, flow, get_run_logger
from prefect.cache_policies import NO_CACHE
from prefect.task_runners import ProcessPoolTaskRunner

# --- 외부 모델 라이브러리 임포트 ---
try:
    HERE = Path(__file__).resolve().parent
    CV_ROOT = HERE.parent.parent / "CosyVoice"
    print("###############CV_ROOT", CV_ROOT)

    # 1) CosyVoice 루트 추가
    if CV_ROOT.exists():
        sys.path.insert(0, str(CV_ROOT))

    # 2) Matcha-TTS 경로 주입 (패키지명이 'matcha')
    MATCHA_ROOT = CV_ROOT / "third_party" / "Matcha-TTS"
    # repo 루트에 'matcha' 디렉터리가 있으면 그 상위만 넣어도 됨
    if MATCHA_ROOT.exists():
        sys.path.insert(0, str(MATCHA_ROOT))
        # 일부 포크/레이아웃은 src/ 아래에 패키지가 있음
        if (MATCHA_ROOT / "src").exists():
            sys.path.insert(0, str(MATCHA_ROOT / "src"))

    # 3) 이제 CosyVoice 임포트 (경로 주입 이후!)
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
    except Exception:
        from cosyvoice.cli.cosyvoice2 import CosyVoice2  # 일부 포크 대비

except Exception as e:
    print("CosyVoice를 찾을 수 없습니다. 프로젝트 폴더 구조/경로를 확인하세요.", e)
    CosyVoice2 = None


# --- ⚙️ 설정 ---
dotenv_path = Path(__file__).resolve().parent.parent.parent / "conf" / ".env"
load_dotenv(dotenv_path=dotenv_path)

MINIO_ENDPOINT_URL = os.getenv("MINIO_ENDPOINT_URL")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET_NAME = os.getenv("MINIO_BUCKET_NAME", "asr-lake")
MINIO_BUCKET_TRAIN = os.getenv("MINIO_BUCKET_NAME", MINIO_BUCKET_NAME)
MINIO_BUCKET_AUDIO_SOURCE = os.getenv("MINIO_BUCKET_AUDIO_SOURCE", MINIO_BUCKET_NAME)
AUDIO_SOURCE_PREFIX = os.getenv("AUDIO_SOURCE_PREFIX", "audio_source/")

DATABASE_URL = os.getenv("DATABASE_URL")

TARGET_SR = 16000
CER_THRESHOLD = float(os.getenv("CER_THRESHOLD", "0.10"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# 메모리 대신 TMP 파일을 써서 업로드(대용량에 유용) 1=on, 0=off
USE_TMP_FILES = os.getenv("USE_TMP_FILES", "0") == "1"

# --- Global Singletons (프로세스별로 별도 인스턴스) ---
_MODELS_AND_REFS: Optional[Dict[str, Any]] = None
_S3_CLIENT = None

_PUNCT_REGEX = re.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~“”‘’…—–·ㆍ、。，．：；（）【】［］｛｝「」『』〈〉《》！？]""")

# -------------------- GPU 가변 유틸 --------------------
def get_visible_gpu_ids():
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env:
        ids = []
        for part in env.split(","):
            part = part.strip()
            if part == "" or part == "-1":
                continue
            if part.isdigit():
                ids.append(int(part))
        if ids:
            return ids
    # env 미설정이면 nvidia-smi로 대체 감지(토치 초기화 방지)
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, check=True
        ).stdout.strip().splitlines()
        return [int(x) for x in out if x.strip().isdigit()]
    except Exception:
        return []

def split_into_shards(items: List[Dict[str, Any]], n_shards: int) -> List[List[Dict[str, Any]]]:
    if n_shards <= 1:
        return [items]
    return [items[i::n_shards] for i in range(n_shards)]

def parse_s3_uri(uri: str) -> Tuple[str, str]:
    """s3://bucket/key → (bucket, key)"""
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an s3 uri: {uri}")
    _, _, rest = uri.partition("s3://")
    bucket, _, key = rest.partition("/")
    return bucket, key

# -------------------- 공통 헬퍼 --------------------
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

def load_audio_from_minio(s3_client: Any, bucket: str, key: str) -> Optional["torch.Tensor"]:
    """MinIO에서 오디오 로드 → mono, TARGET_SR 로 리샘플"""
    import io
    import torch                        # ← 로컬 임포트 (CUDA 초기화 안 됨)
    import torchaudio
    import torchaudio.functional as TAF

    try:
        resp = s3_client.get_object(Bucket=bucket, Key=key)
        buf = io.BytesIO(resp["Body"].read())
        wav, sr = torchaudio.load(buf)          # (C, T) tensor
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True) # mono
        if sr != TARGET_SR:
            wav = TAF.resample(wav, sr, TARGET_SR)
        return wav.to(torch.float32)            # ← torch 참조 OK
    except Exception as e:
        print(f"❌ MinIO 오디오 로딩 실패: s3://{bucket}/{key} - {e}")
        return None

# -------------------- CosyVoice 래퍼/싱글톤 --------------------
def _cv_infer_zero_shot(
    cv,
    synth_text: str,
    prompt_text: str,
    prompt_speech_16k: "torch.Tensor",   # ← 문자열로 지연평가
    *,
    seed: int | None = None,
    text_frontend: bool | None = None
) -> Tuple["torch.Tensor", int]:         # ← 여기도 문자열
    import inspect
    import torch                          # ← 로컬 임포트(안전)
    import torchaudio.functional as TAF   # ← 로컬 임포트(안전)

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

    chunks: list["torch.Tensor"] = []     # ← torch를 타입으로 직접 참조하지 않음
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

_MODELS_BY_DEVICE: dict[int, Dict[str, Any]] = {}

def get_models_and_refs(device_id: int) -> Dict[str, Any]:
    import torch
    import torchaudio
    import torchaudio.functional as TAF
    from faster_whisper import WhisperModel

    global _MODELS_BY_DEVICE
    if device_id in _MODELS_BY_DEVICE:
        return _MODELS_BY_DEVICE[device_id]

    if CosyVoice2 is None:
        raise RuntimeError("CosyVoice2 모듈을 찾을 수 없습니다.")

    # 선택한 물리 GPU로 기본 장치 설정
    if torch.cuda.is_available():
        torch.cuda.set_device(device_id)
        device_str = f"cuda:{device_id}"
    else:
        device_str = "cpu"

    model_dir = os.path.join(CV_ROOT, "pretrained_models", "CosyVoice2-0.5B")
    cv = CosyVoice2(model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=True)
    # 라이브러리 구현에 따라 .device만 바꿔도 되는지 다르므로, 최소한 기본 장치 설정은 보장
    try:
        cv.device = device_str
    except Exception:
        pass

    whisper = WhisperModel(
        os.getenv("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2"),
        device="cuda" if device_str.startswith("cuda") else "cpu",
        device_index=device_id if device_str.startswith("cuda") else 0,
        compute_type="float16" if device_str.startswith("cuda") else "int8",
    )

    engine = create_engine(DATABASE_URL)
    df = pd.read_sql("SELECT speaker_id, audio_uri, transcript FROM audio_source", engine)
    _MODELS_BY_DEVICE[device_id] = {
        "cosyvoice": cv,
        "whisper": whisper,
        "references": df.to_dict("records"),
        # torchaudio/TAF를 쓰는 다른 함수들이 있으니 필요시 보관
        "torchaudio": torchaudio,
        "TAF": TAF,
        "torch": torch,
    }
    return _MODELS_BY_DEVICE[device_id]

# -------------------- Tasks --------------------
@task(name="Fetch Approved Texts", cache_policy=NO_CACHE)
def fetch_approved_texts_task(db_url: str, table_name: str, batch_size: int) -> List[Dict[str, Any]]:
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

@task(name="Process One (local call only)", retries=0)
def process_one_utterance_task(text_record: Dict[str, Any], device_id: int) -> Dict[str, Any]:
    """
    NOTE: 샤드 태스크 내부에서 .fn(...)으로 동기 호출하는 용도.
    Prefect 재시도는 shard 단위에서 관리.
    """
    # 장치별 싱글톤 로드
    md = get_models_and_refs(device_id)
    torch      = md["torch"]
    torchaudio = md["torchaudio"]
    TAF        = md["TAF"]
    cv         = md["cosyvoice"]
    whisper    = md["whisper"]
    from jiwer import cer as cer_metric  # 지연 임포트

    source_id = text_record.get("source_id")
    pron_text = text_record.get("pron_text")

    # 참조 화자 샘플 선택/로드
    import io, tempfile, random, re
    ref_speaker = random.choice(md["references"])
    ref_uri = ref_speaker["audio_uri"]
    try:
        if isinstance(ref_uri, str) and ref_uri.startswith("s3://"):
            ref_bucket, ref_key = parse_s3_uri(ref_uri)
        else:
            fname = str(ref_uri).split("/")[-1]
            ref_bucket, ref_key = MINIO_BUCKET_AUDIO_SOURCE, f"{AUDIO_SOURCE_PREFIX}{fname}"
    except Exception:
        fname = str(ref_uri).split("/")[-1]
        ref_bucket, ref_key = MINIO_BUCKET_AUDIO_SOURCE, f"{AUDIO_SOURCE_PREFIX}{fname}"

    s3_client = get_s3_client()
    ref_audio_tensor = load_audio_from_minio(s3_client, ref_bucket, ref_key)
    if ref_audio_tensor is None:
        return {"status": "failed_ref_load", **text_record}

    # 합성 + STT + QC
    try:
        seed = random.randint(0, 2**31 - 1)
        audio_tensor, sr = _cv_infer_zero_shot(
            cv,
            synth_text=pron_text,
            prompt_text=ref_speaker.get("transcript", "") or "",
            prompt_speech_16k=ref_audio_tensor,
            seed=seed,
            text_frontend=None
        )

        # Whisper
        audio_np = audio_tensor.squeeze(0).cpu().numpy()
        segments, _ = whisper.transcribe(audio_np, beam_size=5, language="ko", vad_filter=True)
        stt_text = "".join([s.text for s in segments]).strip()
        cer = cer_metric(normalize_light(pron_text), normalize_light(stt_text))
        duration_sec = audio_tensor.shape[-1] / sr

        # 업로드 페이로드
        if USE_TMP_FILES:
            tmp_dir = Path(tempfile.gettempdir()) / "tts_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            sid = Path(str(source_id)).stem
            out_path = tmp_dir / f"{sid}_{ref_speaker['speaker_id']}.flac"
            torchaudio.save(str(out_path), audio_tensor, sr, format="flac")
            payload = {"tmp_path": str(out_path)}
        else:
            buf = io.BytesIO()
            torchaudio.save(buf, audio_tensor, sr, format="flac")
            buf.seek(0)
            payload = {"audio_buffer": buf.getvalue()}

        if cer <= CER_THRESHOLD:
            return {
                "status": "completed",
                "stt_text": stt_text,
                "cer": cer,
                "duration_sec": duration_sec,
                "speaker_id": ref_speaker["speaker_id"],
                **payload,
                **text_record,
            }
        else:
            return {"status": "failed_qc", "stt_text": stt_text, "cer": cer, **text_record}

    except Exception as e:
        print(f"❌ ID {source_id}: 예외 - {e}")
        return {"status": "failed_exception", **text_record}

@task(name="Process Shard on Specific GPU", retries=0)
def process_shard_on_gpu_task(records: List[Dict[str, Any]], physical_gpu_id: int) -> List[Dict[str, Any]]:
    # 1) 이 프로세스가 사용할 물리 GPU로 명시 바인딩
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_device(physical_gpu_id)

    # 2) 장치별 싱글톤 로드
    models_and_refs = get_models_and_refs(physical_gpu_id)

    # 3) 순차 처리
    out: List[Dict[str, Any]] = []
    for rec in records:
        out.append(process_one_utterance_task.fn(rec, physical_gpu_id))
    return out

@task(name="Save Final Assets Batch", cache_policy=NO_CACHE)
def save_assets_batch_task(results: List[Dict[str, Any]], db_url: str, source_table: str):
    """성공분만 S3 업로드 + DB 업서트, 실패/성공 상태 일괄 업데이트."""
    if not results:
        return
    s3_client = get_s3_client()

    ok_rows = []
    status_rows = []

    for r in results:
        status = r.get("status")
        source_id = r.get("source_id")

        if status == "completed":
            try:
                audio_key = f"{source_table}/{source_id}_{r.get('speaker_id','unknown')}.flac"
                audio_uri = f"s3://{MINIO_BUCKET_TRAIN}/{audio_key}"

                if USE_TMP_FILES and r.get("tmp_path"):
                    with open(r["tmp_path"], "rb") as f:
                        s3_client.upload_fileobj(f, MINIO_BUCKET_TRAIN, audio_key)
                else:
                    s3_client.upload_fileobj(io.BytesIO(r.get("audio_buffer")), MINIO_BUCKET_TRAIN, audio_key)

                ok_rows.append({
                    "source_table": source_table,
                    "source_id": source_id,
                    "original_text": r.get("content"),
                    "normalized_text": r.get("pron_text"),
                    "stt_result_text": r.get("stt_text"),
                    "audio_uri": audio_uri,
                    "duration_sec": r.get("duration_sec"),
                    "speaker_id": r.get("speaker_id"),
                    "cer": r.get("cer"),
                })
                status_rows.append({"record_id": source_id, "new_status": "completed"})
            except Exception as e:
                print(f"❌ ID {source_id}: 업로드 실패 → 'failed_save' 전환. 에러: {e}")
                status_rows.append({"record_id": source_id, "new_status": "failed_save"})
        else:
            status_rows.append({"record_id": source_id, "new_status": status})

    # DB 벌크 커밋
    engine = create_engine(db_url)
    pk_column = "generated_id"
    try:
        with engine.connect() as conn:
            with conn.begin():
                if ok_rows:
                    df_ok = pd.DataFrame(ok_rows)
                    df_ok = df_ok.drop_duplicates(subset=["source_table", "source_id"], keep="last")
                    df_ok = df_ok.drop_duplicates(subset=["audio_uri"], keep="last")
                    df_ok.to_sql("train_utterances", con=conn, if_exists="append", index=False)
                if status_rows:
                    stmt = text(f"UPDATE {source_table} SET status = :new_status WHERE {pk_column} = :record_id")
                    conn.execute(stmt, status_rows)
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

# -------------------- Flows --------------------
@flow(name="Audio Processing Batch", task_runner=ProcessPoolTaskRunner(max_workers=max(1, len(get_visible_gpu_ids()) or 1)))
def audio_processing_batch_flow(table_name: str, batch_size: int):
    """
    1) 배치 fetch & lock
    2) GPU 개수에 맞춰 샤드 분할
    3) 각 샤드를 해당 GPU 프로세스에 제출(병렬 1개/각 GPU)
    4) 결과 합쳐 일괄 커밋
    """
    log = get_run_logger()
    pending = fetch_approved_texts_task(DATABASE_URL, table_name, batch_size)
    if not pending:
        return 0

    # 현재 실행 시점에 보이는 물리 GPU id 목록
    physical_gpu_ids = get_visible_gpu_ids()
    if not physical_gpu_ids:
        log.warning("⚠️ GPU가 감지되지 않았습니다. CPU로도 실행은 되지만 매우 느릴 수 있습니다.")
        physical_gpu_ids = [ -1 ]  # CPU 샤드 1개로 처리

    # 샤드 분할 (GPU 개수만큼)
    n_shards = len(physical_gpu_ids)
    shards = split_into_shards(pending, n_shards)

    # 샤드별 처리 제출
    futures = []
    for shard, gid in zip(shards, physical_gpu_ids):
        futures.append(process_shard_on_gpu_task.submit(shard, gid))

    # 결과 수집/평탄화
    results: List[Dict[str, Any]] = []
    for fut in futures:
        results.extend(fut.result())

    # 성공분 일괄 커밋
    save_assets_batch_task(results, DATABASE_URL, table_name)
    return len(pending)

@flow(name="Audio Pipeline Orchestrator")
def audio_pipeline_orchestrator(source_table: str, batch_size: int = 100, n_runs: int=2):
    print(f"🚀 Orchestrator 시작: `{source_table}`")
    total = 0
    count = 0
    while True:
        n = audio_processing_batch_flow(source_table, batch_size)
        total += n
        count += 1
        if n == 0 or count >= n_runs:  # 더 이상 잠글 것이 없을 때 종료
            break
    print(f"🏁 Orchestrator 종료. 총 {total}건 처리.")

# -------------------- Entrypoint --------------------
if __name__ == "__main__":
    # 예시: CUDA_VISIBLE_DEVICES="0,1,2,3" python -m dataops.dag.audio_processing_flow
    audio_pipeline_orchestrator(source_table="generated_texts", batch_size=50)
    audio_pipeline_orchestrator(source_table="contextual_generated_texts", batch_size=50)
