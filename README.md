# RegSpeech12 Bangla Dialect ASR

**Current work:** how much labelled audio does an unseen Bangla dialect need?
Chittagong and Rangpur are held out, a model is trained on the other ten
dialects, then adapted with 0 to 120 labelled minutes. Full plan:
`improvement.md`, Parts B and F.

| File | Use it for |
|---|---|
| `bangla_asr_film_local.ipynb` | The thesis experiment, Sections 0 to 12 |
| `bangla_asr_film_inference.ipynb` | Transcribing audio of any length, with review flags |
| `regspeech12_asr_baseline_local.ipynb`, `regspeech12_asr_baseline.ipynb` | The finished all-12 baseline (described further down) |
| `regspeech12_inference.ipynb` | Older inference; the new one replaces it |
| `asr_utils.py`, `dialect_adapters.py`, `adapt/`, `scripts/` | The logic both new notebooks call |

## Running guide: `bangla_asr_film_local.ipynb`

**Before the first run**
1. Select the `.venv` kernel (Python 3.12). See "Running locally" below if
   VSCode picks another one.
2. Make sure `.env` has `HF_TOKEN`; the base model is gated on Hugging Face.
3. Move the feature cache out of OneDrive, because this project folder syncs and
   the cache is about 12,000 files. In PowerShell, before starting VSCode:
   `setx BANGLA_CACHE_DIR "C:\bangla_cache"`.

**Then**
1. Press **Run All** with the defaults. It takes under a minute, because every
   long stage is off. Each prints `skipped`, and the status table in Section 2
   shows what is ready.
2. Optional: set `SMOKE_TEST = True` in Section 1 and Run All. In about 25 minutes
   it runs every stage on a few clips under `./smoke_output/`. Its numbers mean
   nothing; it only proves the plumbing. Set it back to `False` and delete
   `./smoke_output/` afterwards, since it takes about 10 GB.
3. Turn on one flag at a time in Section 1, in this order, and Run All each time:

| Order | Flag | Produces | Time here |
|---|---|---|---|
| 1 | `RUN_TRAIN_BASE10` | `checkpoints_base10/final/`, then M0 | up to ~18 h plus evals (9.3 s/step measured over 13 steps) |
| 2 | `RUN_CACHE_FEATURES` | `cache/features/`, then the hard gate | ~40 min, ~5.3 GB |
| 3 | `RUN_PRETRAIN` | `adapt/base10_sdfilm/adapters.pt` | ~1 h |
| 4 | `RUN_SWEEP` | `results/learning_curves.csv` | ~1 to 2 days (estimate) |
| 5 | `RUN_ACTIVE_LEARNING` | `results/active_learning.csv` | ~1 to 2 days (estimate) |
| 6 | `RUN_S4_PROSODY` (optional) | adds S4 to step 5 | ~1.6 h CPU for `pyin` |

Figures and tables appear in `reports/` from Section 12 as soon as results exist.

**Long runs.** Steps 1 to 5 all resume if stopped. For steps 4 and 5 prefer a
terminal, which survives a kernel crash or VSCode restart:
```
.venv\Scripts\python.exe -m adapt.run_budget_sweep
.venv\Scripts\python.exe -m adapt.run_active_learning
```
Both take `--dialects Chittagong` to run one dialect; the sweep also takes
`--methods M1 M3` and `--limit 4`, and active learning `--strategies S0 S1`.

**Base-10 on Kaggle (optional).** Attach the `regspeech12` dataset, upload the
project code and `configs/heldout.json`, and build the KenLM there with the
notebook's cell, since `lmplz` needs a Linux build. The notebook picks
`BATCH_SIZE=8, GRAD_ACCUM=4` itself on a 16 GB GPU. Save `checkpoints_base10/` as a
versioned Dataset each session, because `/kaggle/working/` is wiped. This path has
not been tested.

### Dos and don'ts

**Do**
- Run the stages in order. Stages check their inputs and skip or stop if something
  is missing.
- Check the seconds-per-step and `nvidia-smi` early in step 1. Shared GPU memory in
  use means NVIDIA's sysmem fallback is spilling to RAM, which is 10 to 20 times
  slower and raises no error.
- Tune learning rates once, on **held-out valid**, by editing
  `configs/protocol.json` before the sweep. The notebook never overwrites that file.
- Label M1 and M3 as **oracle-conditioned** wherever you report them: they are told
  the dialect, because a ten-dialect classifier cannot name an eleventh.
- Report CIs, and report null results plainly.
- Close heavy apps during long runs. This is a 16 GB machine, and a background run
  has already been stopped for low memory while the system was under pressure.

**Don't**
- **Don't warm-start base-10 from `checkpoints/final`, or decode it with
  `checkpoints/5gram.arpa`.** Both have seen the held-out dialects, so every number
  would be invalid. They are only valid as the upper-bound reference.
- **Don't use held-out test** for early stopping or tuning. Only the final report
  reads it.
- Don't raise `DATALOADER_WORKERS` above 0: workers get OOM-killed on this machine.
- Don't raise `BATCH_SIZE` above 2 for step 1 without checking for sysmem spill.
  Peak use at 2 is already ~6.5 GB allocated and ~7.2 GB reserved.
- Don't run the sweep from a terminal and the notebook together: they share the GPU
  and the results CSV.
- Don't retrain base-10 and reuse the old cache or adapter runs. The gate and adapter
  loader compare weight hashes and refuse, on purpose. Delete `cache/features/`,
  `adapt/`'s `base10_sdfilm/` and `runs/`, and `results/` first.
- Don't overwrite `config.json` in a model folder. Run settings go in
  `training_run_config.json` or `run_config.json`.
- Don't read smoke numbers as results, and don't run a smoke test and expect
  `./smoke_output/` to survive: each smoke run deletes it first.

## Running guide: `bangla_asr_film_inference.ipynb`

It needs a saved model but not the corpus, and runs in under a minute. Set these in
Section 2:
- `MODEL_DIR`: uses `checkpoints_base10/final` if it exists, otherwise
  `checkpoints/final`. Each is paired with its own LM automatically.
- `ADAPTER_RUN`: optional, e.g. `adapt/runs/M3_Chittagong_60min_0`. It must have been
  trained on `MODEL_DIR`, or the notebook refuses.
- `USE_KENLM`: `False` gives greedy decoding.
- `REVIEW_ENTROPY`: the flag threshold. 0.55 is a starting value from the sample
  files, not calibrated against real errors. Calibrate it before relying on it.

Call `transcribe("file.mp3")` or `transcribe_folder("folder/", "out.csv")`. Audio
over 20 s is split into overlapping windows and decoded as one sequence. Measured
against real transcripts on ~128 s joined clips, this matches whole-file decoding
(WER 0.779 vs 0.780).

---

# All-12 baseline (finished work)

Thesis baseline notebook (`regspeech12_asr_baseline.ipynb`) for ASR on 12
Bangladeshi regional dialects using the RegSpeech12 corpus. Two interchangeable
model tracks — wav2vec2/IndicWav2Vec CTC (Track A) and Whisper seq2seq with
optional LoRA (Track B) — behind a single `CONFIG.MODEL_TRACK` switch.

**Confirmed corpus layout** (verified against a real Kaggle run): three flat
folders — `train/`, `valid/`, `test/` — of `.wav` files named
`{split}_{region}_{index}.wav`, plus three spreadsheets at the dataset root —
`train.xlsx`, `valid.xlsx`, `test.xlsx` — each with `file_name` and
`transcripts` columns. Region and split are **not** manifest columns; both are
parsed out of the filename by `parse_region()` in the Step 0 / Section 3 cells.
Step 0 also auto-detects which of two known Kaggle mount paths the dataset
landed at (`/kaggle/input/regspeech12` vs.
`/kaggle/input/datasets/mdrezuwanhassan/regspeech12`) — if a third path shows
up, add it to `_CANDIDATE_ROOTS` in Step 0.

## Running on Kaggle

1. Create a new Kaggle Notebook, attach the `regspeech12` dataset, and set the
   accelerator to GPU T4.
2. Upload `regspeech12_asr_baseline.ipynb` (File → Upload Notebook), or paste
   its cells into a new notebook.
3. Run Section 0 first and read its printed tree/manifest/region output —
   it cross-checks every manifest row against the actual `.wav` files on disk
   and fails loudly if any are missing, or if a filename doesn't parse into a
   known region.
4. Pick a preset in Section 1 (CONFIG) matching your goal — see "Switching
   presets" below — and run top to bottom.
5. Training checkpoints land in `/kaggle/working/checkpoints/`; to persist
   them beyond the session, see "Publishing output" in Section 15 of the
   notebook (Save Version → New Dataset from the Output tab).

## Running locally on an 8GB GPU (e.g. RTX 5050)

1. Create the virtualenv with **Python 3.12** specifically, not whatever
   `python`/`py` resolves to by default — `py -3.12 -m venv .venv`. This
   pinned dependency stack (transformers 4.44.2, datasets 2.21.0, tokenizers
   0.19.1, numpy 1.26.4, bitsandbytes 0.43.3, torch 2.13.0, ...) ships
   prebuilt wheels for 3.12; on newer Pythons (e.g. 3.14) several of these
   either need `torchcodec`+FFmpeg for audio decoding, fail to build from
   source (no wheel + no local compiler), or hit stdlib-incompatibility bugs
   in old transitive deps like `dill`.
2. **KenLM now works locally and is on by default** (`USE_KENLM=True`). The
   `lmplz`/`build_binary` tools come from vcpkg (`~/vcpkg`) and the Python
   bindings are built with MSVC; on a new machine the "KenLM native build"
   cell in `regspeech12_asr_baseline_local.ipynb` sets up both (first time
   only, ~15-30 min). Install everything else with:
   ```
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   **That command includes the kenlm line** (`requirements.txt` is shared with
   the Kaggle path). If kenlm fails to build, pip aborts the *entire* install
   (it builds all wheels before installing any), so install from a copy of
   `requirements.txt` with that line removed, then use the build cell above.
3. **If running via Jupyter/PyCharm/VSCode, register this venv as its own
   kernel** — a venv existing on disk does not make an IDE's notebook
   actually execute against it. Kernel selection is separate and easy to
   silently get wrong:
   ```
   .venv\Scripts\python.exe -m pip install ipykernel ipywidgets
   .venv\Scripts\python.exe -m ipykernel install --user --name=bangla-nlp-venv --display-name="Python 3.12 (Bangla NLP .venv)"
   ```
   Then explicitly select **"Python 3.12 (Bangla NLP .venv)"** (or the
   native `.venv`-typed interpreter entry) as the notebook's kernel — in
   PyCharm usually a dropdown in the notebook toolbar or Settings → Jupyter;
   in VSCode, the kernel picker at the top-right of the notebook. If errors
   persist after changing `.venv`'s packages, check the kernel indicator
   first — it's easy to keep executing against a stale kernel tied to a
   different Python install that was never touched by the fix. This project
   also ships `.vscode/settings.json` pinning
   `python.defaultInterpreterPath` to `.venv`, so VSCode should default to
   the right one for new notebooks.
   If a notebook hangs on "Connecting to kernel..." in VSCode with no
   visible error, stale state is the likely cause: kill any leftover
   `python.exe` kernel processes, clear
   `%APPDATA%\jupyter\runtime\*.json`, and reload the VSCode window. To
   confirm what's actually happening (the UI often shows nothing), tail the
   newest `4-Jupyter.log` under `%APPDATA%\Code\logs\` — a `Starting Kernel`
   line with no matching `Kernel successfully started` a few lines later is
   the hang, made visible.
4. In Section 1 (CONFIG), use the `CTC_LOCAL_8GB` or `WHISPER_LORA_LOCAL_8GB`
   preset — both drop `BATCH_SIZE` and raise `GRAD_ACCUM` proportionally to
   keep the effective batch size the same as the Kaggle T4 presets, and enable
   `EIGHT_BIT` + LoRA for the Whisper track to fit in 8GB.
5. Verify `torch.cuda.is_available()` is `True` before a real run — plain
   `pip install torch` on Windows grabs the CPU-only wheel by default. If it
   prints `False`, reinstall from the CUDA wheel index, e.g.
   `pip install torch --index-url https://download.pytorch.org/whl/cu121`
   (match the CUDA version to your installed driver).
6. Use `regspeech12_asr_baseline_local.ipynb`. **Known issue:** its Step 0
   `_CANDIDATE_ROOTS` still points at the old
   `C:\Users\suve5\PycharmProjects\Bangla NLP\models`, which no longer exists,
   so Step 0 stops with an assertion. Add `Path("./models")` as the first entry
   before re-running that notebook. The new notebooks are not affected.
7. Everything else — Sections 2 through 16 — runs identically; only the
   CONFIG values differ from the Kaggle path.

## Switching presets

Section 1 defines `Config` and five commented preset blocks. To use one,
uncomment it (replacing the default `CONFIG = Config()` call) and re-run the
cell:

| Preset | Purpose |
|---|---|
| `SMOKE_TEST` | ~100 samples, 1 epoch, no KenLM — validates the full pipeline runs end-to-end in minutes |
| `CTC_KAGGLE_T4` | Full CTC fine-tune, 16GB T4 |
| `CTC_LOCAL_8GB` | Same as above, batch/grad-accum rescaled for 8GB |
| `WHISPER_LORA_T4` | Whisper-medium + LoRA + 8-bit, 16GB T4 |
| `WHISPER_LORA_LOCAL_8GB` | Whisper-small + LoRA + 8-bit, rescaled for 8GB |

## Resuming from a checkpoint

1. Publish `/kaggle/working/checkpoints/` as a Kaggle Dataset (Section 15 has
   the exact steps) and note its slug, e.g. `you/regspeech12-ctc-run1`.
2. Attach that dataset to your next notebook session via **Add Data**.
3. Set `CONFIG.RESUME_FROM = "/kaggle/input/regspeech12-ctc-run1/checkpoints/final"`
   before running Sections 1–10. Section 7 loads the saved weights; Section
   10's `trainer.train(resume_from_checkpoint=...)` additionally restores
   optimizer/scheduler state if a full `Trainer` checkpoint directory (not
   just the final saved adapter/model) is pointed to.

## CONFIG reference

| Field | Meaning | Safe range / notes |
|---|---|---|
| `MODEL_TRACK` | `"ctc"` or `"seq2seq"` | selects Track A vs Track B end-to-end |
| `MODEL_ID` | HF hub model id | any wav2vec2-family id for `ctc`, any Whisper id for `seq2seq` |
| `USE_LORA` | wrap model in a PEFT LoRA adapter | mainly for Track B; works for Track A too |
| `LORA_R` | LoRA rank | 8–64; higher = more capacity, more VRAM |
| `LORA_ALPHA` | LoRA scaling | typically `2 * LORA_R` |
| `LORA_DROPOUT` | dropout on LoRA layers | 0.0–0.1 |
| `LORA_TARGET_MODULES` | which linear layers get adapters | `["q_proj", "v_proj"]` is a safe default |
| `LANGUAGE` | Whisper generation language | `"bn"` |
| `TASK` | Whisper generation task | `"transcribe"` (not `"translate"`) |
| `BATCH_SIZE` | per-device batch size | 2 (8GB) – 8+ (16GB) |
| `GRAD_ACCUM` | gradient accumulation steps | raise as `BATCH_SIZE` falls, to hold effective batch size constant |
| `LEARNING_RATE` | optimizer LR | ~3e-4 full fine-tune; ~1e-3 with LoRA (LoRA needs a much higher LR — see Section 7 markdown) |
| `NUM_EPOCHS` | training epochs | 1 for smoke test; 10–20 for a real run |
| `WARMUP_STEPS` | LR warmup steps | 10 (smoke test) – 500+ (full run) |
| `FP16` | mixed precision | keep `True` on T4/RTX GPUs |
| `GRADIENT_CHECKPOINTING` | trade compute for memory | keep `True` unless VRAM is abundant |
| `EIGHT_BIT` | load model in 8-bit (bitsandbytes) | mainly for Whisper-medium on 8GB |
| `MAX_TRAIN_SAMPLES` | cap training set size | `None` = full set; set a small int for smoke tests |
| `DIALECT_FILTER` | restrict to specific regions | `None` = all 12; else a list of region names |
| `SAMPLE_RATE` | target audio sample rate | 16000 (do not change unless the corpus differs) |
| `SEED` | global RNG seed | any int |
| `USE_KENLM` | beam search + KenLM decoding (Track A) | default `True`; `False` = greedy decoding, now a real ablation since `ctc_decode()` checks this flag |
| `KENLM_PATH` | path to a prebuilt `.arpa`/binary LM | `None` = build from training transcripts |
| `BEAM_WIDTH` | CTC beam search width | 50–500; higher = slower, marginally better |
| `LM_ALPHA` | LM weight in beam scoring | 0.3–0.8 typical |
| `LM_BETA` | per-word bonus in beam scoring | 0.5–2.0 typical |
| `NORMALIZE_UNICODE` | apply Bengali Unicode normalization | ablation flag — keep `True` to match published protocol |
| `REMOVE_PUNCTUATION` | strip punctuation before scoring | ablation flag — keep `True` to match published protocol |
| `DENOISE` | audio denoising | keep `False` — published baselines used no denoising |
| `OUTPUT_DIR` | checkpoint/output directory | `/kaggle/working/checkpoints` on Kaggle |
| `RESUME_FROM` | path to resume weights/checkpoint from | `None` or a checkpoint directory |
| `SAVE_STEPS` | checkpoint save interval | default 500 in the old notebooks, 200 in `asr_utils.Config` (base-10 training); must equal `EVAL_STEPS` because `load_best_model_at_end=True` |
| `EVAL_STEPS` | eval interval | default 500 in the old notebooks, 200 in `asr_utils.Config`. Patience counts evals, so `Config` uses patience 8 at 200 steps (1,600 steps) in place of 3 at 500 |
| `SAVE_TOTAL_LIMIT` | max checkpoints kept on disk | 2 (Kaggle disk is limited) |
| `DATA_ROOT` | corpus root directory | `/kaggle/input/regspeech12` on Kaggle |
| `USE_WANDB` | enable Weights & Biases logging | `False` by default |
