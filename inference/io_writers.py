#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Writers for exporting transcripts (TXT / SRT / VTT / TSV / JSON).
"""
import json
import os
import re
from typing import Iterable, List, Optional, TextIO


def format_timestamp(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000.0))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: Iterable, file: TextIO):
    for i, seg in enumerate(segments, start=1):
        file.write(f"{i}\n")
        file.write(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n")
        file.write(seg.text.strip() + "\n\n")


def write_srt_file(segments: List, srt_path: str):
    with open(srt_path, "w", encoding="utf-8") as f:
        write_srt(segments, f)


def write_txt_file(segments: List, txt_path: str):
    full_text = "".join(s.text for s in segments).strip()
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text + "\n")
