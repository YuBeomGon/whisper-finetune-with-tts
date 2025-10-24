#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Small helpers for inference.
"""
import os
from datetime import datetime


def add_timestamp_to_filename(path: str, ts: str | None = None) -> str:
    """
    out/transcript.txt -> out/transcript_YYYYMMDD_HHMMSS.txt
    """
    ts = ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    abs_path = os.path.abspath(path)
    base_dir = os.path.dirname(abs_path)
    stem, ext = os.path.splitext(os.path.basename(abs_path))
    stamped = f"{stem}_{ts}{ext}" if ext else f"{stem}_{ts}"
    return os.path.join(base_dir, stamped)
