"""IMPL-P0.1: print a status table of the environment and the Part A §2 fixes."""
import importlib
import json
import os
import shutil
import sys
from importlib import metadata

NOTEBOOK = "regspeech12_asr_baseline_local.ipynb"
FIXES = ["if cfg.USE_KENLM and decoder is not None", "load_best_model_at_end=True", "EarlyStoppingCallback(early_stopping_patience=3)"]
PACKAGES = {"kenlm": None, "pyctcdecode": "pyctcdecode", "librosa": "librosa", "sklearn": "scikit-learn",
            "rapidfuzz": "rapidfuzz", "jiwer": "jiwer", "transformers": "transformers"}


def run() -> dict:
    status = {"python": sys.version.split()[0], "executable": sys.executable}
    import torch
    status["torch"] = torch.__version__
    status["cuda"] = torch.cuda.is_available()
    if status["cuda"]:
        status["gpu"] = torch.cuda.get_device_name(0)
        status["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
    for module, dist in PACKAGES.items():
        try:
            importlib.import_module(module)
            status[module] = metadata.version(dist) if dist else "importable"
        except ImportError as e:
            status[module] = f"MISSING ({e})"

    from scripts.build_base10_kenlm import find_tool
    status["lmplz"] = find_tool("lmplz") or "MISSING"
    status["build_binary"] = find_tool("build_binary") or "MISSING"
    status["free_disk_gb"] = round(shutil.disk_usage(".").free / 1024 ** 3, 1)
    status["project_in_onedrive"] = "onedrive" in os.path.abspath(".").lower()

    if os.path.exists(NOTEBOOK):
        with open(NOTEBOOK, encoding="utf-8") as f:
            source = "".join("".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code")
        for fix in FIXES:
            status[f"fix present: {fix}"] = fix in source

    vocab_path = "checkpoints/final/vocab.json"
    if os.path.exists(vocab_path):
        with open(vocab_path, encoding="utf-8") as f:
            status["all-12 vocab.json entries"] = len(json.load(f))
    for k, v in status.items():
        print(f"{k:58s} {v}")
    return status


if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath("."))
    run()
