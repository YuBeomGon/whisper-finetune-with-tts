"""
One-off: Build policy_sentences (text-only) from official_scripts .txt files using LLM.

Spec:
- Read lines from data/processed/official_scripts/*.txt
- Skip lines < 15 chars and obvious non-content (empty/whitespace)
- For each kept line, call vLLM with a prompt to:
  - if too long, split into 1..N natural sentences
  - return pairs of {content, pron_text} (pron_text is Koreanized digits/units/English)
- Deduplicate by exact content string only
- Insert into policy_sentences table (text-only workflow)

Run:
  python -m dataops.scripts.23_build_policy_sentences --limit-files 5 --dry-run
"""
from __future__ import annotations

import os
import json
import glob
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set

import requests
import pandas as pd
from sqlalchemy import create_engine, text
from tqdm import tqdm
from dotenv import load_dotenv
import re


TTS_ROOT = Path(__file__).resolve().parents[2]
DOTENV = TTS_ROOT / "conf" / ".env.dev"
load_dotenv(dotenv_path=DOTENV)

VLLM_API_URL = os.getenv("VLLM_API_URL", "http://127.0.0.1:27150/v1/chat/completions")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")
DATABASE_URL = os.getenv("DATABASE_URL", "")

OFFICIAL_DIR = TTS_ROOT / "data" / "processed" / "official_scripts"
TARGET_TABLE = "policy_sentences"


PROMPT_PATH = TTS_ROOT / "prompts" / "policy_line_normalization.yaml"
_ALLOWED_PUNCT = set([".", ",", "?", "!"])  # 허용 구두점
_SANITIZE_RE = re.compile(r"[^0-9A-Za-z가-힣\s\.,!?]")

def canonical_compare_key(s: str) -> str:
    """공백과 구두점(.,!?)을 제거한 비교 키. 의미 중복 판정에 사용(옵션)."""
    if not isinstance(s, str):
        return ""
    t = re.sub(r"[\s\.,!?]", "", s)
    return t

def sanitize_text(s: str) -> str:
    """허용 문자만 남기고 나머지 기호 제거. 허용: 한글/영문/숫자/공백/.,!?"""
    if not isinstance(s, str):
        return ""
    s = _SANITIZE_RE.sub("", s)
    # 공백 정리
    s = re.sub(r"\s+", " ", s).strip()
    return s



def iter_lines_from_files(limit_files: Optional[int]) -> List[Tuple[str, int, str]]:
    files = sorted(glob.glob(str(OFFICIAL_DIR / "*.txt")))
    if limit_files is not None:
        files = files[:max(0, int(limit_files))]
    out: List[Tuple[str, int, str]] = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                lines = fh.readlines()
                for i, line in enumerate(lines, start=1):
                    s = sanitize_text(line)
                    if len(s) < 15:
                        continue
                    # capture context: previous 2 and next 2 lines (sanitized)
                    ctx_prev = [sanitize_text(l) for l in lines[max(0, i-3):i-1]]
                    ctx_next = [sanitize_text(l) for l in lines[i:min(len(lines), i+2)]]
                    ctx = "\n".join([t for t in ctx_prev + ctx_next if t])
                    out.append((os.path.basename(f), i, s + ("\n" + ctx if ctx else "")))
        except Exception as e:
            print(f"WARN: read fail {f}: {e}")
    return out


def call_llm_make_pairs(original_line: str, timeout: int = 120) -> List[Dict[str, str]]:
    # load yaml prompt
    try:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            tmpl = f.read()
    except Exception:
        # minimal fallback
        tmpl = (
            "role: TTS normalization\n"
            "task: split and normalize to pron_text\n"
            "output_format: JSON array of {content, pron_text}\n"
            "input: {original_text}\n"
        )
    # split merged original+context by last two lines as context when present
    if "\n" in original_line:
        first_line, _, rest = original_line.partition("\n")
        user_prompt = tmpl.replace("{original_text}", first_line).replace("{context_text}", rest)
    else:
        user_prompt = tmpl.replace("{original_text}", original_line).replace("{context_text}", "")
    payload = {
        "model": VLLM_MODEL_NAME,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    resp = requests.post(VLLM_API_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    # strip triple-fenced json if present
    if "```json" in content:
        content = content.split("```json", 1)[1].rsplit("```", 1)[0]
    content = content.strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # fallback: try to wrap as array if single object
        if content.startswith("{") and content.endswith("}"):
            data = [json.loads(content)]
        else:
            print(f"WARN: JSON parse failed, skipping. content[:200]={content[:200]}")
            return []
    pairs: List[Dict[str, str]] = []
    for item in data:
        c = (item or {}).get("content")
        p = (item or {}).get("pron_text")
        if isinstance(c, str) and isinstance(p, str):
            c_s = sanitize_text(c)
            p_s = sanitize_text(p)
            if len(c_s) >= 15:
                pairs.append({"content": c_s, "pron_text": p_s})
    return pairs


def upsert_policy_sentences(df: pd.DataFrame, engine) -> int:
    if df.empty:
        return 0
    # temp table then upsert by exact content
    with engine.begin() as conn:
        df.to_sql("temp_policy_sentences", conn, if_exists="replace", index=False)
        stmt = text(
            f"""
            INSERT INTO {TARGET_TABLE} (source_file, source_line_no, original_line, is_segmented, segment_index,
                                        content, pron_text, status, verification_status, length_chars)
            SELECT source_file, source_line_no, original_line, is_segmented, segment_index,
                   content, pron_text, 'pending_tts', 'unverified', length_chars
            FROM temp_policy_sentences t
            ON CONFLICT (content) DO NOTHING;
            """
        )
        res = conn.execute(stmt)
        return res.rowcount or 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-files", type=int, default=None)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch-size", type=int, default=500)
    args = ap.parse_args()

    lines = iter_lines_from_files(args.limit_files)
    if args.max_lines is not None:
        lines = lines[:max(0, int(args.max_lines))]
    print(f"INFO: candidate lines: {len(lines)}")

    seen: Set[str] = set()
    seen_canonical: Set[str] = set()
    buffer: List[Dict[str, Any]] = []
    total_inserted = 0
    engine = create_engine(DATABASE_URL) if not args.dry_run else None
    pbar = tqdm(lines, total=len(lines), desc="LLM processing", dynamic_ncols=True)
    for source_file, line_no, original_line in pbar:
        try:
            pairs = call_llm_make_pairs(original_line)
        except Exception as e:
            print(f"WARN: LLM call failed at {source_file}:{line_no}: {e}")
            continue
        seg_idx = 0
        for pr in pairs:
            content = pr["content"]
            pron = pr["pron_text"]
            # dedupe by pron_text (exact + canonical)
            key = canonical_compare_key(pron)
            if pron in seen or key in seen_canonical:
                continue
            seen.add(pron)
            seen_canonical.add(key)
            buffer.append({
                "source_file": source_file,
                "source_line_no": line_no,
                "original_line": original_line,
                "is_segmented": True if len(pairs) > 1 else False,
                "segment_index": seg_idx,
                "content": content,
                "pron_text": pron,
                "length_chars": len(content),
            })
            seg_idx += 1
        # flush batch
        if not args.dry_run and len(buffer) >= args.batch_size:
            df_batch = pd.DataFrame(buffer)
            inserted = upsert_policy_sentences(df_batch, engine)
            total_inserted += inserted
            buffer.clear()
        pbar.set_postfix(insert_ready=len(buffer), inserted=total_inserted)

    # final flush / preview
    if args.dry_run:
        df_preview = pd.DataFrame(buffer)
        print(f"INFO: buffer rows (preview): {len(df_preview)}")
        print(df_preview.head(10))
        return
    if buffer:
        df_batch = pd.DataFrame(buffer)
        total_inserted += upsert_policy_sentences(df_batch, engine)
        buffer.clear()
    print(f"OK: inserted total {total_inserted}")


if __name__ == "__main__":
    main()


