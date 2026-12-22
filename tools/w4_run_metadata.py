#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Small helpers that record reproducibility metadata in result files.

The final submission uses a fixed code snapshot.  Each result file records the
script hash and (when the workspace is a git checkout) the commit hash, the
coverage/quantile definitions, the Monte Carlo draw count and the random seed.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import time


COUNT_QUANTILE_METHOD = "inverted_cdf"
COVERAGE_METHOD = "mc"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=10)
        return out.strip() or "unknown"
    except Exception:
        return "uncommitted"


def script_metadata(script_file: str, root: str) -> dict:
    """Return script identity, content hash and repository commit."""
    abs_script = os.path.abspath(script_file)
    return {
        "script": os.path.basename(abs_script),
        "script_sha256": file_sha256(abs_script),
        "git_commit": git_commit(root),
    }


def run_metadata(root: str, script_file: str, **kwargs) -> dict:
    """Common run metadata.  Keyword arguments override the defaults."""
    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "coverage_method": COVERAGE_METHOD,
        "quantile_method": COUNT_QUANTILE_METHOD,
    }
    meta.update(script_metadata(script_file, root))
    meta.update(kwargs)
    return meta
