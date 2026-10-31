"""IMPL-P1.3: KenLM built from the 10 base dialects' training text only.

If held-out transcripts reach this corpus, Chittagong and Rangpur are not unseen
and RQ1-RQ3 are invalid (Part C check #3), so the acceptance check greps for them.
"""
import torch  # noqa: F401  (must load before pandas on Windows, or c10.dll fails: WinError 1114)
import os
import shutil
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from asr_utils import read_unigrams  # noqa: E402

_VCPKG_TOOLS = os.path.expanduser(os.path.join("~", "vcpkg", "installed", "x64-windows", "tools", "kenlm"))


def find_tool(name: str):
    """vcpkg location on this machine, else PATH (Kaggle builds them with cmake)."""
    local = os.path.join(_VCPKG_TOOLS, name + ".exe")
    return local if os.path.exists(local) else shutil.which(name)


def run(base10_train: pd.DataFrame, heldout_pool: pd.DataFrame, corpus_path: str, arpa_path: str,
        bin_path: str, discount_fallback: bool = False) -> dict:
    lmplz, build_binary = find_tool("lmplz"), find_tool("build_binary")
    assert lmplz and build_binary, ("lmplz/build_binary not found. Run the KenLM build cell in "
                                    "regspeech12_asr_baseline_local.ipynb once (vcpkg, ~15-30 min).")
    os.makedirs(os.path.dirname(arpa_path), exist_ok=True)
    with open(corpus_path, "w", encoding="utf-8") as f:
        for line in base10_train["normalized"]:
            f.write(line + "\n")

    cmd = [lmplz, "-o", "5", "--text", corpus_path, "--arpa", arpa_path, "-S", "40%"]
    if discount_fallback:  # tiny smoke corpora break Good-Turing discounting
        cmd.append("--discount_fallback")
    env = {**os.environ, "PATH": os.path.dirname(lmplz) + os.pathsep + os.environ["PATH"]}
    subprocess.run(cmd, check=True, env=env, capture_output=True)
    subprocess.run([build_binary, arpa_path, bin_path], check=True, env=env, capture_output=True)

    # Acceptance: words only the held-out dialects use must be absent from the LM.
    base_vocab = {t for line in base10_train["normalized"] for t in line.split()}
    held_vocab = {t for line in heldout_pool["normalized"] for t in line.split()}
    held_only = held_vocab - base_vocab
    unigrams = set(read_unigrams(arpa_path))
    leaked = held_only & unigrams
    assert not leaked, f"{len(leaked)} held-out-only tokens reached the LM, e.g. {sorted(leaked)[:5]}"
    assert unigrams <= base_vocab | {"<s>", "</s>", "<unk>"}, "LM has tokens outside the base-10 corpus"
    result = {"unigrams": len(unigrams), "heldout_only_tokens_checked": len(held_only), "leaked": 0,
              "arpa_mb": os.path.getsize(arpa_path) / 1e6, "bin_mb": os.path.getsize(bin_path) / 1e6}
    print(f"KenLM base-10: {result}")
    return result
