# RegSpeech12 Bangla Dialect ASR — Improvement Plan (v3.3)

**v3.3 changelog (2026-10-31):** implementation started (`bangla_asr_film_local.ipynb`). Restored the
five v3.1 decisions, which were missing from v3.2: IMPL-P2.2, the held-out valid set with one fixed
training rule, M2's parameter count, the oracle-conditioning note, and Sylhet's ~36 %. Corrected M3's
trainable count to the measured 1,091,424. Changed IMPL-P1.1 (no decoded audio cache, measured reason
below) and the P2.1 gate criteria. Step statuses below now record real results; **no thesis result
exists yet**, because base-10 has not been trained.

**v3.2 changelog (2026-10-31):** fixed the stale cross-reference (§B.6 → §B.8); renamed the
ambiguous cached-feature file to `h16.npy` (= `hidden_states[16]`, the input to encoder
`layers[16]`) everywhere; flagged that the layer-placement ablation (IMPL-P6.2, layers 8–15) cannot
run from an `h16` cache; added §F.0 (artifact/save/load rules, three-tier config rule, hybrid code
layout) and §F.1 (what the existing all-12 checkpoints can and cannot be used for); made the
IMPL-P6.1 backbone choice explicit; added README/HANDOUT detail. No experiment design was changed.

**v3 changelog (2026-10-28):** added a primary thesis plan — data-efficient
adaptation + active learning for unseen dialects (Part B) — and a step-by-step
implementation guide for it (Part F). The previous novelty, Soft-Dialect FiLM
Adapters (SD-FiLM), is **retained in full** and repositioned as one of the
compared adaptation methods (method **M3**) inside the new plan; see Part D.
Nothing below was deleted — only moved and re-labelled Fixed/Open/[measured]/
[proposed] against the current state of the actual files.

---

# Part A — Status

## 1. Where you actually stand

| | Value |
|---|---|
| Your test WER / CER (KenLM, unicode-norm, no punct) **[measured]** | **0.6645 / 0.3662** — already below BRDialect's 0.741 / 0.406 |
| Regions where you beat the published WER **[measured]** | 11 of 12 |
| Region where you are far *worse* **[measured]** | **Rangpur: 0.7034 vs 0.473**, n=130 test clips (see §4.3 in Part D, and the Rangpur investigation in Part E) |

Per-region test WER, straight from `checkpoints/final/region_report.csv` **[measured]**:

| Region | n (test) | WER | CER |
|---|---|---|---|
| Comilla | 32 | 0.4097 | 0.1566 |
| Tangail | 127 | 0.4372 | 0.1700 |
| Habiganj | 117 | 0.5243 | 0.2367 |
| Narsingdi | 137 | 0.6214 | 0.3218 |
| Narail | 186 | 0.6216 | 0.3191 |
| Barishal | 101 | 0.6631 | 0.3687 |
| **OVERALL** | **2132** | **0.6645** | **0.3662** |
| Sylhet | 762 | 0.6647 | 0.3803 |
| Rangpur | 130 | 0.7034 | 0.4021 |
| Sandwip | 131 | 0.7619 | 0.4421 |
| Noakhali | 28 | 0.7689 | 0.4733 |
| Chittagong | 176 | 0.7961 | 0.4276 |
| Kishoreganj | 205 | 0.8104 | 0.5052 |

So the baseline is done. The thesis question is no longer "can I match the paper" but
**"why do the hard dialects fail, and what fixes it?"** I checked what the errors look like:

| Finding **[measured]** | Number | What it implies |
|---|---|---|
| Test-word OOV rate vs. train vocab | only 5.6–15.7 % per region | Vocabulary is *not* the bottleneck |
| Substitutions as share of ref words | 31–62 %, highest for Chittagong (62 %) | Errors are mostly wrong-sound → wrong-word |
| Deletions (Kishoreganj / Noakhali / Sandwip) | 24 % / 22 % / 20 % | Model silently drops words on the hardest dialects (hyp is ~20 % shorter than ref) |
| Insertions (Sylhet) | 13.6 % vs ≤6 % elsewhere | Sylhet is *over*-generating, opposite failure mode |
| Spelling-variant noise (folding ী/ি, শ/ষ/স, ণ/ন…) | WER 0.6645 → 0.659 (light) → 0.6365 (aggressive upper bound) | Annotator spelling inconsistency is real but only worth ≤3 points. **Not** the main story |
| Test tokens seen *only* in the same region's training text | Chittagong 17.8 %, Narail 10 %, Sandwip 9.8 %, Sylhet 7.9 %, most others 1–5 % | Dialect-specific vocabulary exists but is a small slice; dialect-specific LMs have a low ceiling |
| `<>` markers in references | in 53 % of refs, but WER is identical with/without them (0.7041 both) | They are already stripped by punctuation removal. Non-issue |
| Unicode normalization effect | 0.704 → 0.6645 | Biggest single "free" gain; already on |

**Conclusion that drives the novelty:** errors are acoustic/phonetic, they are dialect-specific
in *kind* (Sylhet inserts, Kishoreganj deletes, Chittagong substitutes), and one set of weights
is serving 12 sound systems. That still motivates dialect-aware acoustic modelling (Part D), but
the **practical** bottleneck for extending this beyond RegSpeech12's 12 dialects is **labelling
cost for new dialects**, which is why Part B is now the primary plan.

---

## 2. Bugs / correctness issues — current status

Checked directly against `regspeech12_asr_baseline_local.ipynb` on 2026-10-28.

- ~~**KenLM on/off ablation is not an ablation.**~~ **Fixed.** `ctc_decode()` now reads
  `if cfg.USE_KENLM and decoder is not None:`. Re-run Section 12 to get the real
  greedy-vs-KenLM number (not yet re-run as of this writing).
- ~~**Sort the label list for pyctcdecode.**~~ **Fixed.** `vocab_list` is now built as
  `[t for t, _ in sorted(get_vocab().items(), key=lambda kv: kv[1])]`, matching the inference
  notebook.
- ~~**No best-model selection.**~~ **Fixed.** `SAVE_STEPS` is now 500 (equal to `EVAL_STEPS`);
  `TrainingArguments`/`Seq2SeqTrainingArguments` now pass `load_best_model_at_end=True`,
  `metric_for_best_model="wer"`, `greater_is_better=False`; both trainers get
  `EarlyStoppingCallback(early_stopping_patience=3)`. Note `checkpoints/final/training_run_config.json`
  **[measured]** still shows `SAVE_STEPS: 100` — that file is a dump from the *old* run that
  produced the current `checkpoints/final/` weights, made before this fix. The fix only affects
  future runs (relevant to Part F's base-10 training step, IMPL-P1.4).
- ~~**Last-cell invalid escape.**~~ **Fixed.** `transcribe("data\cumilla-1.mp3")` →
  `transcribe("data/cumilla-1.mp3")`.
- **Dead vocabulary slots — Open, and more precisely diagnosed than before.**
  `checkpoints/final/vocab.json` has 66 entries (including `<unk>`/`<pad>`, added explicitly by
  `build_ctc_processor`) **[measured]**. `Wav2Vec2CTCTokenizer.get_vocab()` returns **68** entries
  **[measured]** because the tokenizer base class auto-adds `<s>`/`</s>` as `added_tokens`
  (confirmed in `checkpoints/final/added_tokens.json`: `{"<s>": 66, "</s>": 67}`,
  `special_tokens_map.json` lists `bos_token: "<s>"`, `eos_token: "</s>"`) — not duplicate
  `<unk>`/`<pad>` as an earlier pass of this doc guessed. These two tokens never appear in CTC
  training or decoding; they just pad the vocab passed to pyctcdecode and trigger its
  "entries of length > 1" warning. Still harmless to accuracy; still worth excluding before
  building `vocab_list` for `build_ctcdecoder`.
- **EDA hours mislabeled — Open.** Not touched this pass.
- **README is stale — Open.** `README.md` still says `USE_KENLM` defaults to `False`
  **[measured, line 156]** and `SAVE_STEPS` is "500 typical" without noting the code's actual
  current default; `HANDOUT.md` likewise still describes `USE_KENLM=False` as the local default
  **[measured, HANDOUT.md:103,170,177,244]**. Neither has been edited. Also stale: both should say the notebook now builds KenLM via
  vcpkg and defaults `USE_KENLM=True`, and that `training_run_config.json` (not `config.json`)
  holds the training `Config` dump.
- **Do not trust per-region deltas for small regions — Open** (a reporting discipline, not a code
  bug). Table above confirms Noakhali n=28, Comilla n=32 — keep using bootstrap CIs for them.

**New, found during this pass (not a bug — noted so it isn't "rediscovered" later):**
Section 15's save cell already *guards against* clobbering `final/config.json` with the training
`Config` dump — it checks for a pre-existing bad `config.json` (one with `MODEL_TRACK` but no
`architectures` key) and warns; the actual dump goes to the separate
`final/training_run_config.json`. This was apparently a past bug that is already fixed in the
current notebook; `checkpoints/final/config.json` is a valid HF model config
**[measured]** and `training_run_config.json` is the separate `Config` dump **[measured]**, so
this works correctly today.

---

## 3. Cheap wins (no new research, real gains)

Unchanged from the previous version of this doc — ordered by value ÷ effort.

| # | Change | Why it's worth it |
|---|---|---|
| A | **Cache logits once**: run the model over val+test, save fp16 `.npy`. All decoding experiments (α/β, LM variants, greedy vs beam) then become CPU-only and take minutes. Right now every ablation re-runs the GPU forward pass. | Unlocks everything in §3-B and the Part B feature cache (Part F, Phase 2) |
| B | **Tune LM α/β/beam on *validation* logits** with a grid (α∈{0.2…1.0}, β∈{0…3}) using `decoder.reset_params(alpha=, beta=)` + `decode_batch`. Tune on val, report on test. (`reset_params` and `decode_batch` both exist on the installed `pyctcdecode`'s `BeamSearchDecoderCTC` — verified by introspection; `calibrate_alpha_beta()` does not exist.) | Untuned α=0.5/β=1.5 are guesses, so there is likely some free gain; also gives the missing greedy-vs-KenLM number |
| C | **Temperature-sample dialects**: sample dialect *d* with probability ∝ n_d^0.5 (override `Trainer._get_train_sampler`). Sylhet is ~36 % of train clips (6,100 / 17,049 **[measured]**), Noakhali/Comilla ~1.3 % each. | Standard multilingual-ASR trick; directly targets the imbalance |
| D | **SpecAugment + speed perturbation (0.9/1.0/1.1)** in the collator. Set `mask_time_prob`, `mask_time_length`, `layerdrop` explicitly in `from_pretrained` (print `model.config` to see what the checkpoint actually uses). | Cheapest regulariser for 80 h of data |
| E | `group_by_length=True`, eval batch size ≥ 8 with `torch.autocast`, sort test set by length. Eval currently uses the *training* batch size of 2. | Several-× faster eval/training |
| F | Convert `5gram.arpa` → binary with `build_binary` (you already have it). | Faster load, lower RAM |
| G | **Inference notebook:** chunk long audio at ≤ 20 s (Silero VAD or fixed windows with 1–2 s overlap) — training clips average ≈ 17 s and wav2vec2 attention is quadratic, so the multi-minute `sylheti`/`ctg` mp3s are out-of-distribution *and* a memory risk. `transcribe_folder` also drops the normalized text (only saves `transcription_raw`). Use `decode_batch` instead of per-item `decode`. **[measured: still not implemented — `regspeech12_inference.ipynb` has no chunking/VAD code as of this pass]**. Folded into Part F, IMPL-P5.2. | Makes the demo robust and honest |

---

# Part B — Primary thesis plan: data-efficient adaptation to unseen dialects

**Title idea:** *"How Much Data Does a New Dialect Need? Data-Efficient Adaptation and Active
Learning for Low-Resource Bengali Dialect ASR"*

## B.1 Motivation

The thesis's practical goal is transcribing dialect audio that has **no transcripts**.
Bangladesh has far more regional varieties than RegSpeech12's 12, and the real bottleneck for
covering a new one is **labelling cost**, not model architecture — a fine-tuned wav2vec2 already
beats the published baseline on 11/12 dialects (Part A). SD-FiLM alone (Part D) is a solid but
incremental contribution: dialect-conditioned FiLM/adapter methods already exist for other
languages/accents [to verify — e.g. Gong et al. 2022's layer-wise accent adapters for ASR,
and related accent-conditioning work; see the literature checklist in §B.8, do not cite titles or
authors here as confirmed until checked]. Framing the question as **"how many labelled minutes
does a brand-new, unseen dialect need, and can we choose which minutes to label more cleverly
than random"** is a stronger, more defensible thesis contribution, and reuses the same
frozen-backbone + cached-feature design that already fits this machine's 8 GB VRAM.

## B.2 Research questions

- **RQ1.** How does WER on an unseen dialect change with 0 / 15 / 30 / 60 / 120 labelled minutes
  of adaptation data?
- **RQ2.** Which adaptation method (M0–M4, §B.4) is most data-efficient per labelling-minute
  budget?
- **RQ3.** Does actively selecting which clips to label (S1–S4, §B.5) beat random selection
  (S0), and by how many labelled minutes at a fixed target WER?

## B.3 Held-out dialects

| Dialect | Role | Test clips **[measured]** | Why |
|---|---|---|---|
| **Chittagong** | primary | 176 | Large enough test set for stable per-budget WER; a peripheral, phonologically distinct dialect with the highest substitution rate (62 %) and highest region-exclusive-vocabulary share (17.8 %) in Part A's error analysis — a genuinely hard, informative target |
| **Rangpur** | secondary | 130 | The one dialect where the all-12 model is *worse* than BRDialect's published number (0.7034 vs 0.473) — testing whether more labelled data (vs. the full-data model) closes that gap is directly relevant to Part E's Rangpur investigation |

**Not used as primary targets:** Comilla (n=32 test) and Noakhali (n=28 test) **[measured]** —
too few test clips for a stable learning curve; per-budget WER on them would have very wide
bootstrap CIs. They may still appear as a stretch/appendix result if time allows.

## B.4 Methods compared (RQ2)

All methods adapt a **frozen "base-10" backbone** — the existing all-12 recipe retrained with
Chittagong and Rangpur excluded from training (built in Part F, Phase 1). "Params" below are
*trainable* parameter counts for the adaptation step, not the frozen backbone.

| ID | Method | Trainable params | Notes |
|---|---|---|---|
| **M0** | Zero-shot base-10 | 0 | No adaptation at all — the floor |
| **M1** | Dialect-embedding only | 32 **[measured]** | Load the IMPL-P2.2 adapters **frozen**, add a new 32-dim row to the embedding table, train **only that row** — the Part D "few-shot new dialect" stretch goal, promoted to a first-class method |
| **M2** | Plain bottleneck adapters, unconditioned | **1,057,280 [measured]** = 8 × (1024×64+64 + 64×1024+1024) | **Fresh** adapters trained on the held-out budget alone, no pre-training, no dialect information; FiLM is zeroed and frozen. The architecture of SD-FiLM's control C1 (Part D) |
| **M3** | SD-FiLM adapters | **1,091,424 [measured]** = 1,057,280 down/up + 33,792 FiLM + 10×32 base rows + 32 new row | Load the IMPL-P2.2 adapters and add the new row, then train **both** on the held-out budget. The existing novelty (Part D), evaluated as a data-efficient-adaptation method |
| **M4** | Full fine-tune of top N layers (reference only) | all unfrozen top-layer params (large) | Run only at 1–2 budget points (e.g. 60, 120 min) as an upper-capacity reference, not swept at every budget — full fine-tuning at 8 GB VRAM is the slow path this whole plan is designed to avoid |
| **Upper bound** | The existing all-12-dialect model (Part A) | — | Trained with Chittagong/Rangpur *included* — the ceiling these methods are adapting toward |

**Parameter cross-check [computed]:** the 12-dialect module of Part D is 1,091,456 = 1,057,280 down/up +
33,792 FiLM (8 × 4,224) + 384 embedding (12 × 32). The 10-row module here is 1,091,392; a new row adds 32.

**M1 and M3 are oracle-conditioned on a held-out dialect.** They are given the dialect identity (a
one-hot on the new row), because a classifier trained on ten dialects cannot predict an eleventh.
This is Part D's regime U, not its predicted-posterior regime M. State this wherever their numbers
are reported.

**M1 needs IMPL-P2.2; it is not optional.** Up-projections initialise to zero, so without pre-trained
adapters an embedding row receives exactly zero gradient.

## B.5 Selection strategies (RQ3)

Run as an active-learning loop over the held-out dialect's **training pool** (its own `train/`
clips, held out from base-10 training — see Part F IMPL-P1.2): select a batch of unlabelled
clips → "label" them (use the ground-truth transcript already in the manifest — this is a
simulated-oracle active-learning study, not live annotation) → adapt → re-score the remaining
pool with the updated model → repeat.

| ID | Strategy | Signal |
|---|---|---|
| S0 | Random | Uniform sampling — the baseline every other strategy must beat |
| S1 | Uncertainty | Mean per-frame entropy of the base (or current-round) model's CTC posteriors |
| S2 | Diversity | k-means clustering (`sklearn.cluster.KMeans` — present in this env) on pooled hidden-state embeddings; sample across clusters so selections aren't redundant |
| S3 | Hybrid | Uncertainty × diversity (e.g. rank by entropy within diversity-balanced clusters) |
| S4 | *(optional)* Hybrid + prosody | S2/S3 diversity features extended with per-utterance F0 statistics (`librosa.pyin` — present in this env: mean, range, slope, voiced ratio). Motivated by reports of pitch-accent differences in Chittagonian — **[to verify, needs a dialectology citation before this motivation is stated as fact in the thesis text]** |

## B.6 Evaluation & reporting

- 3 random subsets/seeds per (method, budget, dialect) point; paired bootstrap, 1,000 resamples,
  95 % CI.
- **Main figure:** WER vs. labelled minutes, one line per method/strategy, with the M0 zero-shot
  and all-12 upper-bound as horizontal reference lines.
- **Annotation-savings table:** minutes needed per strategy to reach a target WER (e.g. halfway
  between zero-shot and upper bound).
- S/D/I (substitution/deletion/insertion) breakdown per budget, reusing Part A's existing
  per-region error analysis.
- Report pooled-over-both-held-out-dialects as the headline, per-dialect tables as supporting
  evidence (Chittagong n=176 and Rangpur n=130 are both large enough individually; pooling just
  tightens the CIs further).

## B.7 Deliverable: human-in-the-loop transcription tool

The same entropy score used for S1 doubles as a practical feature: the inference notebook
(Part F IMPL-P5.2) flags low-confidence segments of a new transcription for human review —
turning the active-learning signal into a usable workflow, not just an offline metric.

## B.8 Risks

- The base-10 training run (Part F IMPL-P1.4) is the single expensive step everything else
  depends on — budget real wall-clock time for it and checkpoint/resume it (Trainer's own
  `resume_from_checkpoint`, already supported).
- Active learning may only marginally beat random selection; the learning curves (RQ1/RQ2) still
  stand as a result even if RQ3 is a null result, provided it's reported with honest CIs.
- Small test sets (Comilla/Noakhali excluded for this reason, see §B.3) — Chittagong/Rangpur are
  bigger but still finite; report CIs on every headline number.
- Active learning for ASR, and few-shot/data-efficient accent/dialect adaptation, both have prior
  work. Claim **"to our knowledge, the first systematic study of this for Bengali regional
  dialects"** only after the literature check below — never "first" unqualified.

**Literature to check before writing the related-work section (do not invent citations; these
are search topics, not confirmed references):**
- Active learning for ASR / speech recognition (sample selection strategies, uncertainty sampling
  for CTC/seq2seq ASR).
- Few-shot / data-efficient dialect and accent adaptation for ASR (adapter- or embedding-based).
- Parameter-efficient adapters for self-supervised speech models (wav2vec2/HuBERT-family
  adapters, bottleneck/LoRA-style).
- Any existing Bengali-dialect-specific adaptation work beyond the RegSpeech12/BRDialect papers
  already used as the baseline in Part A.

---

# Part C — Validity checks

(Existing §6, kept and expanded.)

1. **Speaker/session leakage.** The split is a stratified random 80/10/10 over utterances
   (identical region counts in valid and test). If utterances from the same recording appear in
   train and test, then (a) WER is optimistic, and (b) any dialect-ID classifier (Part D) can
   cheat via speaker/channel. Quick checks: duplicate or near-duplicate transcripts across splits,
   shared named entities (e.g. the same names recurring in `train` and `test`), and
   nearest-neighbour speaker similarity. Implemented as Part F IMPL-P0.2; **not yet run as of this
   pass.**
2. Whether the corpus provides a speaker/session ID anywhere. **[measured: no — region is parsed
   from the filename pattern `{split}_{region}_{index}.wav` via `parse_region()`; there is no
   speaker/session column in `train.xlsx`/`valid.xlsx`/`test.xlsx`]**. State this as a limitation
   in the thesis.
3. **New for Part B — held-out dialect leakage into the LM/vocab.** For any "base-10" run, the
   KenLM corpus (Section 8's `lm_corpus.txt` equivalent) and the CTC character vocabulary must be
   built **only** from the 10 non-held-out dialects' training transcripts. If Chittagong/Rangpur
   text leaks into the n-gram LM or the vocab, those dialects are not actually "unseen" and
   RQ1–RQ3 are invalidated. This is why Part F has a dedicated step (IMPL-P1.3) to rebuild the
   KenLM model from the base-10 corpus and verify held-out-only tokens are absent from it.

---

# Part D — Secondary novelty: SD-FiLM

(Existing §4 and §4.5, kept in full. It now serves as **method M3** in Part B, and its few-shot
"new dialect via `E[d]`" stretch goal is promoted to **method M1**, §B.4.)

### D.1 One-sentence pitch

> Predict a *soft* dialect posterior from the audio, turn it into a dialect embedding, and use it
> to FiLM-modulate small bottleneck adapters in the top layers of a frozen, already-fine-tuned
> wav2vec2 — one shared model that adapts its acoustic processing per dialect, with a built-in
> graceful fallback when the dialect is uncertain.

### D.2 Why this is the right idea *for your data*

- **Not 12 separate LoRA adapters:** Noakhali has 222 train clips (≈1 h), Comilla 254.
  Independent adapters would be starved. A shared adapter whose behaviour is steered by a
  *low-dimensional embedding* shares statistical strength across all 12.
- **Not hard routing / MoE:** a wrong dialect guess would send the utterance to the wrong expert.
  The soft mixture `z = p @ E` means an uncertain posterior produces an intermediate, safe
  embedding. This is the main design decision to defend in the thesis.
- **Fits 8 GB:** backbone frozen, ~**1.09 M** trainable params **[measured on
  `checkpoints/final` with `dialect_adapters.py`'s `DialectFiLMAdapters`, layers 16–23,
  bottleneck=64, d_emb=32]**, no optimizer state for the 315 M backbone weights, and only the top
  layers store activations.
- **Targets the measured failure:** acoustic substitutions + dialect-specific deletion/insertion
  behaviour, not vocabulary.
- **Honest scope:** accent/dialect-conditioned adapters exist for other languages (see the
  literature checklist in §B.8). The contribution here is applying and rigorously evaluating the
  idea on Bangla regional dialects (RegSpeech12), with the soft-posterior design and the controls
  below — write "to our knowledge, not previously evaluated on RegSpeech12", not "first".

### D.3 What's already built — `dialect_adapters.py`

**Re-verified against the current file on 2026-10-28:**

| Check | Result |
|---|---|
| `DialectFiLMAdapters.__init__` zero-inits the up-projection (`nn.init.zeros_(u.weight/bias)`) | **[measured]** — confirmed in the current `dialect_adapters.py`, so the module is an exact identity at init |
| Trainable params (adapters on layers 16–23, bottleneck 64, `d_emb` 32) | **1,091,456** per the original measurement against `checkpoints/final`; backbone trainable = 0 when `freeze_backbone(model)` is called |
| `set_dialect_posterior(p=None)` → `z = 0` (unconditioned control) | **[measured, by inspection]** — `self._z = None if p is None else p.to(self.emb.dtype) @ self.emb`, and the forward hook falls back to `h.new_zeros(...)` when `self._z is None` |
| Hook wiring | `attach(model)` registers a forward hook on `model.wav2vec2.encoder.layers[layer_idx]` for each adapted layer; `detach()` removes them cleanly |

Mechanism per adapted layer *k*: `h ← h + Up_k( GELU(Down_k h) ⊙ (1+γ_k(z)) + β_k(z) )`,
with `(γ_k, β_k) = Linear_k(z)` and `z = p @ E`. Passing `p=None` gives `z=0`, i.e. the
**same module, same parameter count, no dialect information** — the control you need (C1 below).

### D.4 Pipeline (4 steps)

**Step 1 — Dialect posterior (cheap; also the go/no-go test).**
Run the frozen fine-tuned model once over train/val/test with `output_hidden_states=True`,
mean-pool a middle layer (try 12 and 16) with the attention mask, cache as `.npy`.
Fit multinomial logistic regression → `p(d|x)`. For **train** use 5-fold *out-of-fold*
`predict_proba` so the adapters are trained on posteriors with realistic noise, matching
test-time conditions.

> **Go/no-go:** if test dialect-ID accuracy is < ~75 %, conditioning on predicted posteriors
> won't help — stop and fall back to unconditioned adapters only (method M2 in Part B).
> (Caveat: if the corpus split leaks speakers across train/test, accuracy is inflated — see
> Part C check #1.)

**Step 2 — Train only the adapters, from the `final` checkpoint.**

```python
from dialect_adapters import DialectFiLMAdapters, freeze_backbone

freeze_backbone(model)
adapters = DialectFiLMAdapters(model.config.hidden_size, layers=range(16, 24)).attach(model)
model.dialect_adapters = adapters            # registers params so Trainer optimises them
model.gradient_checkpointing_disable()       # frozen lower layers store no activations anyway

# collator: add  batch["dialect_p"] = tensor (B, 12)  from the cached out-of-fold posteriors
class CondTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        p = inputs.pop("dialect_p", None)
        if p is not None: adapters.set_dialect_posterior(p.to(model.device))
        return super().compute_loss(model, inputs, return_outputs, **kw)
    def prediction_step(self, model, inputs, *a, **kw):
        p = inputs.pop("dialect_p", None)
        if p is not None: adapters.set_dialect_posterior(p.to(model.device))
        return super().prediction_step(model, inputs, *a, **kw)
```

LR ≈ 1e-3 for adapters (they start from identity, so a high LR is safe), 3–5 epochs, early stop
on val WER. Save with `torch.save(adapters.state_dict(), ...)` separately from the backbone.
Combine with Part A §3-C (dialect temperature sampling) here.

**Step 3 — Decode.** Cache the new logits; decode with the tuned KenLM from Part A §3-B.

**Step 4 — Report with controls:**

| ID | System | Isolates |
|---|---|---|
| C0 | Your current `final` | baseline |
| **C1** | Same adapters, trained same steps, **`p=None`** (no dialect info) — same as method **M2** in Part B | "just more capacity / more training" — **the key control** |
| **M** | Adapters conditioned on **predicted** posterior — same as method **M3** in Part B | the real method |
| U | Adapters conditioned on **oracle one-hot** label | ceiling: how much a perfect dialect-ID would give |
| X | Adapters given a **shuffled/wrong** dialect label at test | sanity: the model must get *worse*, proving it uses the signal |

**Review-feedback additions (new in v3):**
- **Simpler baselines B1/B2:** B1 = a single additive dialect bias/embedding injected once
  (bias-adaptation style, no bottleneck/FiLM at all); B2 = FiLM shift-only (`β(z)` applied, `γ(z)`
  fixed at 0 — i.e. no scaling, only an additive shift). These sit *below* M2/C1 in capacity and
  show whether the bottleneck-adapter structure itself is doing anything beyond a bias term.
- **Layer-placement ablation:** compare adapters on layers 8–15 vs 16–23 vs an alternating subset,
  holding bottleneck/`d_emb` fixed, to justify the 16–23 choice rather than asserting it.
- **Report macro-average across regions alongside the overall micro-average** — the current
  OVERALL row in Part A's table is a micro-average dominated by Sylhet (762/2132 test clips);
  a macro-average (mean of the 12 per-region WERs) better reflects "does this help the typical
  dialect" rather than "does this help the typical *utterance*".

**Claim you can make** if M < C1 on paired bootstrap (1,000 resamples, 95 % CI excluding 0):
*dialect conditioning, not extra capacity, causes the gain.* Report overall (micro **and** macro),
per-region, plus S/D/I breakdown — a good outcome is Kishoreganj deletions and Sylhet insertions
both shrinking.

### D.5 Free secondary results from the same pipeline

- **Dialect similarity map:** the dialect classifier's confusion matrix / posterior overlap *is*
  a model-derived dialect-distance matrix. Cluster it (dendrogram) and compare with geography
  (Sylhet–Habiganj, Noakhali–Comilla, Chittagong–Sandwip are the expected neighbours).
- **Uncertainty gating:** plot WER vs. posterior max-probability. If low-confidence utterances do
  no worse than C1, the soft-mixture design is validated.
- **Few-shot new dialect** — now method **M1** in Part B, §B.4, evaluated on the same
  budget/seed grid as every other method rather than as a one-off stretch goal.

### D.6 Risks

- Predicted-dialect gain could be small if dialect-ID relies on speaker/session cues rather than
  dialect (see Part C). The U (oracle) row tells you whether the ceiling is even worth chasing.
- If M ≈ C1, that is still a publishable negative result *because* of the oracle/shuffle controls
  (it would show a single model is already implicitly dialect-aware).
- Gains will likely concentrate in the large dialects (Sylhet n=762); small-region claims need
  CIs.

---

# Part E — Analyses, cut list, research questions

(Existing §5, §7, §8, kept; §8 updated so Part B's RQs are primary.)

## E.1 Analyses worth running regardless (cheap, mostly CPU, use `predictions.csv`)

1. **Per-region S/D/I table** (already computed in Part A — it's the most informative table in
   the thesis so far).
2. **Top substitution pairs per dialect** with the folding-table share (shows which errors are
   orthographic vs. phonetic). Mention the spelling-noise floor (≤3 WER points) so reviewers
   can't dismiss your WER as "label noise".
3. **Rangpur investigation (the anomaly):** you beat the published number everywhere except
   Rangpur (0.7034 vs 0.473, +0.23). Its OOV rate is among the highest (12.2 %) and deletions are
   17.8 %; the worst utterances (WER ≈ 1.0) are heavy Rangpuri (`কতা`, `এলা`, `দেহি`) where the
   hypothesis is unrelated. Check: Rangpur's true train hours (the 0.53 h in the EDA is the
   2,000-clip sample, so ≈4–5 h after scaling), clip SNR, and whether the published system used a
   different protocol for that region. Either it is a genuine weakness of your model (a good
   thesis finding) or a protocol difference (worth a footnote). **Part B's Rangpur adaptation
   curve (§B.3) is now the quantitative follow-up to this question** — if even 120 labelled
   minutes close most of the gap, it's a data problem; if not, it's acoustic/architectural.
4. Bootstrap CIs for all headline numbers.

## E.2 What was cut or changed, and why

| Old item | Decision | Reason |
|---|---|---|
| Finish training | Folded into the best-checkpoint + early-stopping fix (Part A §2) | Your call; partial runs are fine for testing |
| Deep error analysis | **Kept, grounded** (Part A §1, Part E §E.1) with measured numbers | Strongest cheap contribution |
| Augmentation | Kept as cheap win (Part A §3-C, D); dropped MUSAN noise mixing | Corpus is conversational phone-style audio; speed-perturb + SpecAugment first |
| 12 dialect LoRAs / MoE | **Replaced by SD-FiLM** (Part D) | Tiny regions can't train their own adapters; hard routing is brittle |
| Bigger models (large-v3, MMS-1B) | Deprioritised | Do not fit comfortably for full fine-tuning on 8 GB; `facebook/mms-300m` (same size class as your model) is the realistic comparison if you want one |
| LM enhancement | Reduced to α/β tuning (Part A §3-B); external corpora / neural rescoring optional | Measured OOV is low and dialect-only vocab is a small slice. BanglaBERT is an encoder (ELECTRA), not a causal LM, so it can't directly rescore beams |
| `calibrate_alpha_beta()` | **Corrected** | Does not exist in the installed `pyctcdecode` — re-verified this pass; `reset_params`/`decode_batch` do |
| Leave-one-dialect-out ×12 | **Replaced** by the classifier-derived similarity map (Part D §D.5) **and now also by Part B's held-out-dialect adaptation study**, which does a *principled* two-dialect leave-out instead of 12 full retrains | 12 full trainings are infeasible on an 8 GB laptop GPU; 1 base-10 retrain (Part F Phase 1) is |
| `<>` marker problem | **Removed** | Already stripped; WER identical with/without (measured) |
| Denoising / SNR | Kept only as an input to the Rangpur check | |
| BERTScore / human eval | Optional | Needs a Bangla encoder and annotators; low priority |
| Stats + multi-seed | Kept as bootstrap CIs + paired bootstrap, now applied to both Part B and Part D | Adapters/adaptation runs train fast enough for 3 seeds; the backbone doesn't |
| Phonology claims (e.g. "Chittagong /r/→/ɹ/") | Don't cite without a dialectology source | Illustrative, not verified. Same caution now applies to the §B.5 S4 pitch-accent motivation |

## E.3 Research questions and contributions (updated)

**Primary (Part B):**
- **RQ1** How does WER on an unseen dialect change with labelled-minute budget?
- **RQ2** Which adaptation method is most data-efficient per budget?
- **RQ3** Does active selection beat random selection, and by how much?

**Secondary (Part A/D, supporting):**
- **RQ4** What kinds of errors does a fine-tuned Bangla ASR make per dialect? → S/D/I profile,
  OOV and spelling-noise floor (Part A §1, Part E §E.1).
- **RQ5** Does soft dialect conditioning beat an equal-capacity unconditioned adapter? → C1 vs M
  (Part D §D.4), reframed as M2 vs M3 inside the Part B budget sweep.
- **RQ6** How much would perfect dialect knowledge help, and how does the model's own dialect
  space relate to geography? → U row, similarity dendrogram (Part D §D.4–D.5).

**Contributions:**
1. A measured error-structure analysis of 12 Bangla dialects (Part A).
2. A labelled-data-efficiency study for unseen Bangla dialects, comparing embedding-only,
   unconditioned-adapter, SD-FiLM, and full-fine-tune adaptation under matched budgets, with
   random vs. active data selection (Part B) — the primary contribution.
3. SD-FiLM, a ~1 M-parameter, 8 GB-friendly dialect-conditioning method with
   oracle/shuffle/no-condition/simpler-baseline controls (Part D), evaluated both standalone and
   as one method inside contribution 2.
4. A model-derived dialect similarity map (Part D §D.5).

---

# Part F — Implementation guide

## How to use this guide

A future session should be pointed at **one** `IMPL-<id>` step. Before starting it: read that
step's `Depends on` steps' **Outputs** (to know what already exists on disk and in what shape),
re-read the **Hard facts** box below, then execute **only** that step. When finished, edit this
file to change that step's `Status: TODO` to `Status: DONE` and add one line stating the actual
result (e.g. the measured number from its Acceptance check). Do not re-derive earlier steps' work
from scratch, and do not start a step whose dependencies are not yet `DONE`.

## F.0 Saving, loading and config rules (apply to every step)

**Never overwrite `config.json`.** It is the Hugging Face model config. The training/experiment
config dump is always `run_config.json` (or the existing `training_run_config.json`).

Every run directory (`./adapt/runs/{method}_{dialect}_{budget}min_{seed}/`) must contain:
- `adapter.pt` — the **best-validation** adapter weights only (not last step). No optimizer state
  for short adapter runs (they are cheap to rerun; optimizer state just bloats disk).
- `run_config.json` — method, held-out dialect, budget (minutes), seed, selection strategy,
  LR/patience/eval interval/max updates, backbone path **and a weight hash** (e.g. sha256 of
  `model.safetensors`), vocab size, script version/hash, date.
- `adapter_meta.json` — for SD-FiLM-type methods: dialect-row order (list of 12 or 13 names),
  adapted layer range, bottleneck size, `d_emb`, parameter count.
- `embedding_row.pt` — for M1 only: the single trained new embedding row.
- `metrics.json` and `predictions.csv` — WER/CER on the held-out test set + per-clip hypotheses.
- If the embedding table is extended (12 → 13 rows), save it under a **new name**
  (e.g. `emb_13row.pt`); never overwrite the original 12-row table.

Loading code must check `adapter_meta.json` and `run_config.json` against the loaded backbone
(weight hash, vocab size, layer range) and raise on mismatch — a silently mismatched adapter
gives plausible-looking but meaningless WER.

**Three-tier config rule.**
1. *Experiment axes* (swept, CLI flags): method, held-out dialect, budget, seed, selection strategy.
2. *Protocol constants* (frozen in one `configs/protocol.json`, never swept): patience 3, eval every
   50 updates, cap 2,000 updates, held-out valid set size, KenLM/vocab built from base-10 text only.
3. *Tunables* (LR, bottleneck, `d_emb`): tune **once** on the held-out *validation* set, then freeze
   and record in `protocol.json`. Never tune on the held-out test set, and never per method on test.

**Hybrid code layout.** Importable modules (`asr_utils.py`, `adapt/*.py`) hold logic; thin CLI
scripts (`scripts/*.py`) run sweeps and write CSVs to `results/`; one small `analysis.ipynb` only
reads `results/*.csv` and draws plots/tables. No experiment logic lives in the notebook.

## F.1 What the existing all-12 checkpoints can and cannot be used for

`./checkpoints/final/`, `./checkpoints/checkpoint-*` and `./checkpoints/5gram.arpa` were trained
on all 12 dialects, including the two (Chittagong, Rangpur) that Part B treats as unseen.
- **Not valid** as the base-10 backbone, as a warm start for it, or as the LM for base-10 decoding:
  they have seen the held-out audio, transcripts and characters, which would invalidate every
  data-efficiency number (Part C leakage rule).
- **Valid and useful as:** the *upper-bound reference* (all-12 model on the same held-out test
  clips = "what if we had all the data"); the source of error analysis and `predictions.csv`
  (Part E); and the backbone for the optional all-12 SD-FiLM controls (IMPL-P6.1).
- The base-10 model starts from the pretrained `ai4bharat/indicwav2vec_v1_bengali` with a
  vocabulary built from base-10 text only.
- Reusable *code* (not weights): `Config`, `load_regspeech12` (`DIALECT_FILTER`), the normalizer,
  collator, KenLM build cell, `run_inference` / per-region report, the inference notebook.

## Hard facts about the environment (verbatim — design every step around these)

- Windows, Python 3.12 `.venv`, VSCode kernel, RTX 5050 Laptop 8 GB VRAM, 16 GB system RAM, data
  on SSD at `./models/` (train/valid/test folders + xlsx).
- `DATALOADER_WORKERS` must stay 0: worker processes OOM-killed on this machine. Any speedup must
  come from pre-decoding / caching, not multiprocessing.
- Serial on-the-fly audio decode was the main training bottleneck (~79 s/step at `BATCH_SIZE=2`,
  `GRAD_ACCUM=16`).
- Current all-12-dialect model: test WER 0.6645 / CER 0.3662 (KenLM + unicode norm + punct
  removal) vs BRDialect 0.741 / 0.406. Rangpur is the one large regression (0.7034 vs 0.473).
- KenLM CLI tools come from vcpkg; `.arpa` lives at `./checkpoints/5gram.arpa` and is built from
  training transcripts in Section 8 of the local notebook.
- Region is parsed from filenames (`{split}_{region}_{idx}.wav`) via `parse_region()`; there is no
  speaker ID column.
- `Config.DIALECT_FILTER: Optional[List[str]]` already exists in the local notebook's `Config`
  dataclass and is applied per-split inside `load_regspeech12()` **[measured]** — reuse it rather
  than writing new filtering logic; it applies the *same* filter to every split in one call, so a
  base-10/held-out split needs **two separate `Config` instances / `load_regspeech12()` calls**
  (one with `DIALECT_FILTER` = the 10 non-held-out regions, one with `DIALECT_FILTER` = the 2
  held-out regions) — see IMPL-P1.2.
- New code goes in **new** files (`asr_utils.py`, `scripts/*.py`, `adapt/*.py`, new notebooks).
  Never silently restructure `regspeech12_asr_baseline_local.ipynb`; if a step must touch it,
  that's stated explicitly in the step (only IMPL-P5.2 touches `regspeech12_inference.ipynb`, and
  no step touches the training notebook).

## Dependency graph

```
P0.1 (env check)      P0.2 (leakage check)      P0.3 (asr_utils.py)
                                                        |
P1.1 (pre-decode audio)   P1.2 (heldout split, needs P0.3)
        \                     /
         \                   v
          \            P1.3 (base-10 KenLM, needs P1.2)
           \                 |
            v                v
            P1.4 (train base-10, needs P1.1 + P1.2 [+P1.3 for decoding])
                   |
                   v
            P1.5 (evaluate base-10)
                   |
                   v
            P2.1 (feature cache, needs P1.1 + P1.2 + P1.4)
             /          \
            v            v
      P2.2 (pre-train shared adapters,     P4.1 (selection scores, needs P1.1 + P2.1)
            needs P1.4 + P2.1)                      |
            |                                       |
            v                                       |
      P3.1 (adapter trainer on cache)               |
            |                                       |
            v                                       v
      P3.2 (budget sweep)  <-------------->  P4.2 (AL loop, needs P3.1 + P4.1)
            |                                       |
            v                                       v
      P3.3 (plots/tables)                   P4.3 (annotation-savings analysis)
            \                                       /
             \                                     /
              v                                   v
                    P5.1 (S/D/I per method/budget, needs P3.2 + P4.2)

P5.2 (inference notebook upgrade, needs P4.1 for the entropy score; touches
      regspeech12_inference.ipynb directly) -- can run in parallel with Phase 3/4

P6.1..n (SD-FiLM controls C1/M/U/X, B1/B2, layer ablation -- needs P2.1's cache;
         independent of Phase 3/4, can run in parallel)
```

---

### IMPL-P0.1  Confirm environment + current state
- Status: DONE. `scripts/env_status.py`: GPU, KenLM tools and all Part A fixes confirmed.
- Depends on: none
- Goal: Produce a single printed status table so every later step starts from verified facts,
  not assumptions.
- Files to create / modify: `scripts/env_status.py` (new).
- Inputs: the active `.venv`; `regspeech12_asr_baseline_local.ipynb`; `checkpoints/final/`.
- Outputs: stdout only (optionally tee to `reports/env_status.md`). No files are required to
  exist afterward.
- Procedure:
  1. Print `torch.__version__`, `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`.
  2. Print whether `kenlm`, `pyctcdecode`, `librosa`, `sklearn`, `rapidfuzz` import successfully
     and their versions where available.
  3. Grep the local notebook's source cells (via `nbformat` or plain JSON load — do not use
     `papermill`/execute it) for the literal strings `"if cfg.USE_KENLM and decoder is not None"`
     and `"load_best_model_at_end=True"` to confirm the Part A §2 fixes are present verbatim.
  4. Print `len(json.load(open("checkpoints/final/vocab.json")))` and compare to
     `Wav2Vec2CTCTokenizer(...).get_vocab()` length, to reconfirm the 66-vs-68 fact live rather
     than trusting this doc.
- Memory/compute notes: trivial, CPU-only, seconds.
- Acceptance check: script runs to completion and prints all of the above with no exceptions.
- Pitfalls: loading the notebook JSON is not the same as having an executed kernel state — this
  step reads *source text*, it does not run the notebook.

### IMPL-P0.2  Leakage check script
- Status: DONE. `reports/leakage_report.md`: 0 exact and 0 near-duplicate transcripts for all split pairs (best real Rangpur match 62.5; a planted duplicate scored 98.6). 2,133 rare tokens occur in both train and test. **This does not rule out shared speakers.**
- Depends on: none
- Goal: Quantify speaker/session leakage risk between splits (Part C check #1).
- Files to create / modify: `scripts/leakage_check.py` (new).
- Inputs: `./models/train.xlsx`, `./models/valid.xlsx`, `./models/test.xlsx` (manifest columns:
  file name column, transcript column — detect via the same `find_col` fallback logic as the
  notebook's Section 3, don't hardcode column names).
- Outputs: `reports/leakage_report.md` (new, few KB) with, per region: count of
  exact-duplicate normalized transcripts across any two splits; count of near-duplicate pairs
  (character-level Jaccard or `rapidfuzz.fuzz.ratio` ≥ a stated threshold, e.g. 90) across splits;
  a handful of example pairs (<=10) printed for manual eyeballing.
- Procedure:
  1. Load all three manifests, apply the same `normalize_bengali`-equivalent normalization used
     in the training notebook (copy the function into `asr_utils.py` first — see IMPL-P0.3 — and
     import it here rather than re-implementing it).
  2. For each pair of splits (train/valid, train/test, valid/test), build normalized-transcript
     sets and report exact-match overlap counts, grouped by region.
  3. For near-duplicates, use `rapidfuzz.process.cdist` (already installed, confirmed) on a
     reasonably sized sample per region (cap at a few thousand pairs per region to keep this
     CPU-only run under a few minutes) rather than an all-pairs cross join on the full 17k×2.1k
     train/test sets.
  4. Report rare/distinctive named tokens (e.g. words appearing in ≤3 transcripts total) that
     recur identically across train and test.
- Memory/compute notes: CPU-only; cap pairwise comparisons as above to stay fast on 16 GB RAM.
- Acceptance check: `reports/leakage_report.md` exists, is non-empty, and states a concrete
  overlap count (even if it's "0 exact duplicates found") per split pair.
- Pitfalls: don't naively do an O(n²) `rapidfuzz` all-pairs comparison across the full train/test
  (17,049 × 2,132) — cap per-region sample size first.

### IMPL-P0.3  Shared utilities module
- Status: DONE. `python asr_utils.py` reproduces WER 0.6645 / CER 0.3662 and every per-region row exactly.
- Depends on: none
- Goal: One importable module so later scripts don't re-implement normalization/decoding/metrics
  and so numbers stay identical to the notebook's.
- Files to create / modify: `asr_utils.py` (new, project root).
- Inputs: `regspeech12_asr_baseline_local.ipynb` (copy function bodies verbatim from its
  Section 5 `normalize_bengali`, Section 3 `parse_region`/manifest-loading helpers, Section 9
  `compute_wer_cer`, Section 8 `ctc_decode` — with the `cfg.USE_KENLM` fix already applied); the
  existing `checkpoints/final/predictions.csv`.
- Outputs: `asr_utils.py` exposing at minimum: `normalize_bengali(text, normalize_unicode,
  remove_punctuation)`, `parse_region(file_name)`, `load_manifest(path)`, `compute_wer_cer(refs,
  hyps)`, `ctc_decode(logits, decoder, use_kenlm, beam_width)`, `bootstrap_ci(values, n_resamples,
  alpha)`.
- Procedure:
  1. Copy each function's body from the notebook cell-for-cell (do not "improve" the logic — any
     behavior change would make numbers stop matching Part A's measured table).
  2. Add `bootstrap_ci` (new, not in the notebook): paired bootstrap over per-utterance WER/CER
     values, returning (mean, lo, hi) at a given confidence level.
  3. Write a short `if __name__ == "__main__":` smoke test that loads
     `checkpoints/final/predictions.csv`, recomputes overall WER/CER with
     `compute_wer_cer`, and asserts it matches the measured 0.6645/0.3662 within floating-point
     tolerance.
- Memory/compute notes: trivial.
- Acceptance check: running `python asr_utils.py` reproduces WER≈0.6645, CER≈0.3662 from
  `checkpoints/final/predictions.csv` (assert with a tolerance of 1e-3).
- Pitfalls: `predictions.csv` columns must be inspected first (don't assume column names) — read
  its header before writing the smoke test.

---

### IMPL-P1.1  Pre-decode audio to disk
- Status: CHANGED, DONE. `scripts/build_audio_index.py` writes `cache/audio/index.csv` only (21,313 clips, 100.3 h). **No `.npy` copy:** `soundfile` reads a WAV in ~4 ms, against ~190 ms through `datasets.Audio` **[measured]**, so skipping `datasets` gives the speedup and a ~14 GB copy would add nothing. float16 would also lose precision on the 557 PCM_32/FLOAT clips. All clips are already 16 kHz mono.
- Depends on: none
- Goal: Eliminate repeated on-the-fly audio decoding (the ~79 s/step bottleneck) for every later
  step that needs waveforms, by caching decoded audio once.
- Files to create / modify: `scripts/predecode_audio.py` (new).
- Inputs: `./models/{train,valid,test}/*.wav` + the three `.xlsx` manifests.
- Outputs: `./cache/audio/{split}/{file_stem}.npy` (float16, mono, 16 kHz waveform arrays) for
  every clip in all three splits, plus `./cache/audio/index.csv` with columns `path, split,
  region, n_samples, duration_s, transcript`. Expected total size: roughly the same order as the
  raw audio (float16 ≈ half the size of float32 PCM, but WAV files may already be compressed
  differently — report the actual total at the end rather than assuming).
- Procedure:
  1. For each split, read the manifest, resolve audio paths the same way
     `load_regspeech12()` does (reuse `asr_utils.parse_region` for the region column).
  2. Decode each file with `soundfile.read` (or `librosa.load(sr=16000, mono=True)` if the source
     isn't already 16 kHz mono — check `sf.info(path).samplerate`/`channels` first rather than
     assuming), cast to `float16`, save with `np.save`.
  3. Append a row to the index with split/region/n_samples/duration/transcript.
  4. At the end, print total clip count per split and total on-disk size of `./cache/audio/`.
- Memory/compute notes: process one file at a time (no batching needed); this is I/O-bound, not
  VRAM-bound; fine to run with plain Python loops, no DataLoader.
- Acceptance check: index row count equals 17,049 / 2,132 / 2,132 for train/valid/test
  **[measured target, from Part A §3 data-loading cell]**; spot-check 5 random files per split by
  re-reading the `.npy` and comparing `float16→float32` round-trip against a fresh
  `soundfile.read` of the original (allow fp16 rounding tolerance, e.g. max abs diff < 1e-2 on
  normalized samples); print total cache size on disk.
- Pitfalls: confirm sample rate/channel count per-file rather than assuming all clips are already
  16 kHz mono — RegSpeech12 source files may vary; resample/downmix explicitly if not.

### IMPL-P1.2  Held-out split definition
- Status: DONE. `configs/heldout.json`, `configs/protocol.json`: held-out pool 2,443 clips (11.41 h), valid 306, test 306; no held-out character is missing from the base-10 vocabulary.
- Depends on: IMPL-P0.3 (uses `parse_region`/manifest loading conventions)
- Goal: A single, deterministic, reusable definition of the base-10 / held-out-dialect split that
  every later step reads instead of re-deriving.
- Files to create / modify: `configs/heldout.json` (new).
- Inputs: the three `.xlsx` manifests (for region names/counts to double check against Part A's
  measured table).
- Outputs: `configs/heldout.json` with fields: `heldout_regions: ["Chittagong", "Rangpur"]`,
  `base10_regions`: the other 10 region names exactly as `parse_region()` emits them (verify exact
  spelling/casing against the manifest — don't hand-type guesses), `seed: 42`.
- Procedure:
  1. Load the train manifest, apply `parse_region` to every filename, take the sorted unique set
     of region strings, assert it has exactly 12 entries and that `"Chittagong"` and `"Rangpur"`
     (spelled exactly as they appear) are both present.
  2. Write `base10_regions` as the remaining 10.
  3. Document in a comment field (or a sibling `configs/heldout.md`) that:
     - **base-10 training/validation** = `load_regspeech12(cfg)` with
       `cfg.DIALECT_FILTER = base10_regions`, applied to the `train`/`validation` splits.
     - **held-out pool** (for adaptation/active-learning) = `load_regspeech12(cfg)` with
       `cfg.DIALECT_FILTER = heldout_regions`, taking only the `train` split's rows (these are
       clips the held-out dialects' speakers produced, usable for simulated-oracle adaptation).
     - **held-out valid** = the same filtered load, `validation` split only. Used for **every** early
       stop and hyperparameter choice in Phases 3, 4 and 6.
     - **held-out test** = the same filtered load, `test` split only — never touched during
       adaptation, only for final WER reporting.
     - These are **three separate `load_regspeech12()` calls with two different `Config`
       instances** (one `DIALECT_FILTER=base10_regions`, one `DIALECT_FILTER=heldout_regions`),
       because `DIALECT_FILTER` applies uniformly across whichever splits a single call loads.
  4. **Fixed training rule, for every method, budget and seed in Phases 3, 4 and 6:** early stop on
     held-out valid greedy WER, patience 3 evaluations, evaluated every 50 optimizer updates, at most
     2,000 updates, best-valid weights kept. Lives in `configs/protocol.json`.
- Memory/compute notes: trivial.
- Acceptance check: `base10_regions` has 10 entries, `heldout_regions` has exactly
  `["Chittagong", "Rangpur"]`, and `len(base10_regions) + len(heldout_regions) == 12`; print the
  held-out pool size (expect it to equal the two regions' train-split row counts — report the
  actual numbers, don't assume).
- Pitfalls: region name spelling must come from `parse_region()`'s actual output, not from this
  document's prose (which may abbreviate/capitalize differently than the code).

### IMPL-P1.3  Leakage-free KenLM for base-10
- Status: DONE. 57,048 unigrams; 0 of 8,248 held-out-only tokens in the LM. The check runs as an assertion.
- Depends on: IMPL-P1.2
- Goal: A KenLM model built **only** from the 10 non-held-out dialects' training transcripts, so
  Chittagong/Rangpur remain genuinely unseen (Part C, check #3).
- Files to create / modify: `scripts/build_base10_kenlm.py` (new).
- Inputs: `configs/heldout.json`; the train manifest; the `lmplz`/`build_binary` binaries already
  used by Section 8 of the local notebook (via vcpkg — reuse the same path-detection logic from
  that cell rather than re-finding the binaries from scratch).
- Outputs: `./checkpoints_base10/5gram_base10.arpa` and its `build_binary`-converted `.bin`
  (filename `5gram_base10.bin`).
- Procedure:
  1. Load the train manifest, filter to `base10_regions` only (per IMPL-P1.2), normalize
     transcripts with `asr_utils.normalize_bengali` (same settings as the main run:
     `NORMALIZE_UNICODE=True, REMOVE_PUNCTUATION=True`), write one normalized line per utterance
     to a temp corpus file.
  2. Run the same `lmplz -o 5 --text <corpus> --arpa <out>.arpa` invocation pattern as Section 8.
  3. Convert to binary with `build_binary` (addressing Part A §3-F as a side effect).
- Memory/compute notes: CPU-only, same cost class as the existing Section 8 cell.
- Acceptance check: pick 5–10 tokens that appear in Chittagong/Rangpur training transcripts but
  nowhere in the other 10 dialects' transcripts (compute this set via a simple vocabulary diff);
  grep the base-10 `.arpa` file and confirm **none** of them appear as unigrams. Also confirm the
  `.arpa`/`.bin` files exist and are non-empty.
- Pitfalls: a token being absent from the *n-gram* file doesn't guarantee it's absent from
  *everywhere* — the CTC character vocabulary (IMPL-P1.4) must separately be built from the same
  base-10-only corpus, or character-level leakage can still happen even with a clean LM.

### IMPL-P1.4  Training script/notebook for base-10
- Status: CODE DONE (`adapt/base10.py`, resume verified in smoke). 9.3 s per optimizer step over 13 real steps at BATCH_SIZE=2, GRAD_ACCUM=16, peak 6.5 GB allocated. **Real training not run.**
- Depends on: IMPL-P1.1, IMPL-P1.2 (and should use IMPL-P1.3's base-10 KenLM for its own decoding)
- Goal: Produce the frozen backbone every Part B/D method adapts from, trained on 10 dialects only.
- Files to create / modify: `train_base10.ipynb` (new notebook, copied structure from
  `regspeech12_asr_baseline_local.ipynb`) **or** `scripts/train_base10.py` (new script) — prefer
  whichever this session can iterate on faster; do not edit the existing training notebook in
  place.
- Inputs: `./cache/audio/` (IMPL-P1.1), `configs/heldout.json` (IMPL-P1.2),
  `./checkpoints_base10/5gram_base10.*` (IMPL-P1.3).
- Outputs: `./checkpoints_base10/final/` (model, processor, vocab, `training_run_config.json`,
  region report, predictions — same file set as `checkpoints/final/`), intermediate
  `./checkpoints_base10/checkpoint-*` dirs.
- Procedure:
  1. Reuse the existing `Config` dataclass (import it rather than redefining it, if feasible from
     a script; otherwise copy it verbatim) with `DIALECT_FILTER = base10_regions`,
     `OUTPUT_DIR = "./checkpoints_base10"`, `KENLM_PATH` pointed at
     `./checkpoints_base10/5gram_base10.bin`, and all five of the Part A §2 fixes already applied
     (`SAVE_STEPS = EVAL_STEPS = 200`, `load_best_model_at_end=True`,
     `metric_for_best_model="wer"`, `greater_is_better=False`,
     `EarlyStoppingCallback(early_stopping_patience=8)`; changed from 500 and 3 for more frequent
     checkpoints, with patience scaled to keep about the same stopping window, 1,600 vs 1,500 steps).
  2. Build a lightweight `Dataset`/`torch.utils.data.Dataset` that reads pre-decoded `.npy`
     waveforms from `./cache/audio/{split}/` (via the index CSV) instead of lazily decoding WAVs —
     this is the actual speed fix; feature extraction in the collator stays as in the original
     notebook (do that part on the fly per batch, not pre-extracted, to avoid multiplying on-disk
     size — same rationale the original notebook gives in Section 6).
  3. Keep `DATALOADER_WORKERS=0` (hard constraint).
  4. Train; checkpoint/resume via the Trainer's own `resume_from_checkpoint`.
- Memory/compute notes: must fit the same 8 GB VRAM budget as the existing `CTC_LOCAL_8GB`
  preset (`BATCH_SIZE=2, GRAD_ACCUM=16, FP16=True, GRADIENT_CHECKPOINTING=True` unless the
  pre-decoded-audio speedup frees enough headroom to safely raise `BATCH_SIZE` — if changing it,
  verify no VRAM-to-RAM spillover per the existing notebook's "CUDA Sysmem Fallback Policy" note
  in Section 1, not just that training doesn't crash).
- Acceptance check: measure and print steps/sec, compare against the documented ~79 s/step
  baseline (expect faster, since audio decode is no longer on the critical path — report the
  actual measured number, don't assume a specific speedup factor); log the first eval WER.
- Pitfalls: this is the single most expensive step in the whole plan — checkpoint frequently and
  verify `resume_from_checkpoint` actually resumes (not restarts) before leaving it running
  unattended.

### IMPL-P1.5  Evaluate base-10
- Status: CODE DONE (notebook Section 6, smoke only). Needs P1.4.
- Depends on: IMPL-P1.4
- Goal: Confirm the base-10 model is reasonable (sanity check) and produce method **M0**
  (zero-shot on held-out dialects) for Part B.
- Files to create / modify: `scripts/eval_base10.py` (new).
- Inputs: `./checkpoints_base10/final/`; the 10-dialect test subset; the held-out test subset
  (Chittagong/Rangpur test clips, per IMPL-P1.2).
- Outputs: `./checkpoints_base10/final/region_report_10dialect.csv` (sanity numbers on the 10
  trained dialects, for comparison against the equivalent rows of the existing all-12
  `region_report.csv`); `results/m0_zeroshot.csv` (per-utterance predictions + WER on Chittagong
  and Rangpur test sets — this **is** method M0 in Part B's budget sweep, budget=0).
- Procedure:
  1. Run inference (reuse `asr_utils.ctc_decode`) over the 10-dialect test set; compute per-region
     WER/CER; compare each region's number to the corresponding row in the existing all-12
     `checkpoints/final/region_report.csv` — expect similar, not identical, numbers (less training
     data per effective epoch-equivalent since 2 dialects' data is gone, but same architecture).
  2. Run inference over the held-out (Chittagong+Rangpur) test set with the same model — this is
     the zero-shot M0 result referenced throughout Part B.
- Memory/compute notes: inference-only, fits easily within the existing eval batch-size guidance
  (Part A §3-E).
- Acceptance check: `results/m0_zeroshot.csv` exists with one row per held-out test utterance;
  print M0's WER for Chittagong and Rangpur separately — these numbers anchor the bottom of every
  Part B learning curve, so sanity-eyeball them against Part A's all-12 numbers for the same two
  regions (0.7961 / 0.7034) — M0 should be **worse** than those (less training data), not better.
- Pitfalls: don't reuse `checkpoints/final`'s predictions by accident — this step must run a fresh
  forward pass with the `checkpoints_base10` weights.

---

### IMPL-P2.1  Cache frozen base-10 hidden states / logits
- Status: CODE DONE (`scripts/cache_features.py`). ~0.8 s per clip, so ~40 min for 3,055 clips. **Gate changed:** path exact (< 1e-3), mean |logit diff| < 0.01, frame agreement ≥ 99.9 %. Max diff is reported, not gated: on 120 clips float16 moved single logits by up to 0.49 while transcripts stayed within 0.05 % (greedy) and 0.23 % (KenLM). Live path measured 0.0.
- Depends on: IMPL-P1.1, IMPL-P1.2, IMPL-P1.4
- Goal: Make every later adaptation/active-learning/dialect-ID experiment CPU-only by caching the
  frozen base-10 model's outputs once (mirrors Part A §3-A's logit-caching cheap win, extended to
  hidden states).
- Files to create / modify: `scripts/cache_features.py` (new).
- Inputs: `./checkpoints_base10/final/`; `./cache/audio/` (IMPL-P1.1); the held-out pool and
  held-out test sets (IMPL-P1.2).
- Outputs: for every held-out-pool and held-out-test clip: `./cache/features/{clip_id}/h16.npy`
  (fp16, shape `(T, hidden_size)` = `hidden_states[16]` from `output_hidden_states=True`, i.e. the
  **input to `encoder.layers[16]`** — the adapter-input point. Configurable via `--layers`, default
  `16`; see the layer-ablation caveat below for why `8` may also be needed), `./cache/features/{clip_id}/logits.npy` (fp16, final CTC logits), and mean-pooled
  embeddings at layers 12 and 16 (`pooled_l12.npy`, `pooled_l16.npy`, shape `(hidden_size,)`, for
  Part D's dialect-ID classifier). Expect this to be the largest cache on disk — report actual
  total GB at the end rather than assuming it fits comfortably in 16 GB RAM (it should be read
  from disk per-batch during Phase 3/4, not all loaded into RAM at once).
- Procedure:
  1. Load `checkpoints_base10/final` model+processor; `model.eval()`; no gradients
     (`torch.no_grad()`).
  2. For each clip, read the pre-decoded `.npy` waveform (IMPL-P1.1), run the feature extractor +
     forward pass with `output_hidden_states=True`.
  3. Save the requested layer's hidden state, the final logits, and the attention-mask-weighted
     mean-pool at layers 12/16.
  4. Batch this on GPU where VRAM allows (reuse the eval-batch-size guidance from Part A §3-E —
     sort by length, batch size ≥ 8 if it fits) but keep `DATALOADER_WORKERS=0`.
- Indexing note: `hidden_states[0]` is the post-positional-conv embedding, and `hidden_states[i]`
  is the input to `layers[i]`; for this stable-layer-norm model the *last* entry (`[24]`) already
  has `encoder.layer_norm` applied. The acceptance check below verifies the `h16` → layers 16–23
  → `layer_norm` → head path reproduces `logits.npy`.
- Layer-ablation caveat: IMPL-P6.2 adapts layers 8–15 and alternating sets starting at 8, which
  need `hidden_states[8]` as input — an `h16` cache cannot serve them. Either run the cache with
  `--layers 8,16` on a **subset** (e.g. one dialect's held-out pool clips) or have P6.2 run full
  forward passes for those two configurations. Decide before running P2.1 and report the extra GB.
- Memory/compute notes: GPU forward-pass only (no backward), so this fits well within 8 GB even
  at larger batch sizes than training; watch disk usage, not VRAM, as the limiting resource.
- Acceptance check: for 5 random clips, reconstruct the final logits by feeding the cached
  `h16` hidden state through the model's own remaining encoder layers (16–23) + the final
  `encoder.layer_norm` (stable-layer-norm model) + CTC head
  directly (bypassing the lower layers), and confirm the result matches the directly-cached
  `logits.npy` within fp16 tolerance — this proves the cache is actually reusable for Phase 3's
  adapter training (which only needs to run layers 16–23 forward from the cached `h16` input).
- Pitfalls: get the attention-mask handling right for mean-pooling (padded positions must be
  excluded, not just zero-averaged) or the layer-12/16 dialect-ID embeddings will be systematically
  biased by clip length.

### IMPL-P2.2  Pre-train shared SD-FiLM adapters on the 10 base dialects
- Status: CODE DONE (`adapt/pretrain_base10.py`); needs a real base-10 model. On the all-12 stand-in, 300 updates took 3.3 min.
- Depends on: IMPL-P1.4, IMPL-P2.1
- Goal: The shared `DialectFiLMAdapters` (layers 16–23, bottleneck 64, 10-way embedding) that M1 and
  M3 load, trained on the base dialects' train split with early stopping on their valid split.
- Files to create / modify: `adapt/pretrain_base10.py` (new).
- Inputs: `./checkpoints_base10/final/`; base-10 train and valid views. Held-out dialects never appear.
- Outputs: `./adapt/base10_sdfilm/adapters.pt`, `adapter_meta.json` (ordered dialect rows),
  `run_config.json`, `train_log.csv`.
- Procedure: one-hot conditioning on the true dialect; dialects sampled ∝ n_d^0.5 (§3-C); LR 1e-3.
  **Input path decision: live forward through the frozen layers 0–15**, not cached h16. The cap of
  4,000 updates at batch 4 is about one pass over 14,606 clips, so a ~25 GB cache would be read about
  once. Evaluated every 200 updates on 400 stratified clips, patience 3.
- Memory/compute notes: about 0.55 s per update **[measured]**, so about 1 hour at the cap.
- Acceptance check: `adapters.pt` exists; best valid WER is below the update-0 WER (adapters identity).
- Pitfalls: the row order must travel with the weights (`adapter_meta.json`), or the new row misaligns.

---

### IMPL-P3.1  Adapter trainer on cached features
- Status: CODE DONE (`adapt/train_on_cache.py`). On the all-12 stand-in, 200 steps on 10 clips took M2 and M3 from CTC loss 0.94 to 0.0004; M1 moved slowly (0.942 to 0.928 in 150 steps), as expected of 32 params.
- Depends on: IMPL-P2.1, IMPL-P2.2
- Goal: A training loop that runs only the top adapted layers (16–23) + chosen adaptation method,
  starting from cached `h16` states (`hidden_states[16]`), for methods M1–M4 (M0 needs no training — it's IMPL-P1.5).
- Files to create / modify: `adapt/train_on_cache.py` (new).
- Inputs: `./cache/features/*/h16.npy` for the held-out pool's selected subset; ground-truth
  transcripts (from the held-out pool index); `dialect_adapters.py` (for M3; M2 reuses its
  `DialectFiLMAdapters` with `set_dialect_posterior(None)` always, i.e. the existing C1 control
  mechanism — don't write a separate module for M2).
- Outputs: a trained adapter/embedding state dict at `./adapt/runs/{method}_{dialect}_{budget}
  min_{seed}/adapter.pt`, plus a training log.
- Procedure:
  1. Build a small model wrapper that takes a cached `h16.npy` tensor as input and runs only
     `model.wav2vec2.encoder.layers[16:24]` + `model.lm_head` (or equivalent CTC head) forward —
     verify the exact attribute path against the loaded model object, don't assume
     `model.lm_head` without checking `type(model)` is `Wav2Vec2ForCTC` first.
  2. For M1: load the IMPL-P2.2 adapters frozen, add an 11th row, train only that row.
  3. For M2: fresh adapters with FiLM zeroed and frozen, `set_dialect_posterior(None)` always, trained
     on the held-out budget only. Does not load `adapters.pt`.
  4. For M3: load the IMPL-P2.2 adapters, add an 11th row, train both. M1 and M3 use a one-hot on the
     new row (oracle conditioning, §B.4).
  5. CTC loss against the ground-truth transcript (reuse the processor's tokenizer from
     `checkpoints_base10/final`).
  6. Acceptance-test the pipeline before any real sweep: overfit a 10-clip subset to near-zero
     training loss.
- Memory/compute notes: trivial VRAM/RAM — this never touches the frozen lower layers or raw
  audio, only small cached tensors and 8 encoder layers' worth of activations.
- Acceptance check: the 10-clip overfit test reaches near-zero CTC loss within a few hundred
  steps — proves the data plumbing (cached features → labels → loss) is wired correctly before
  trusting any budget-sweep number.
- Pitfalls: double-check the CTC head's expected input shape/dtype against what layer 23's output
  actually produces — a silent shape mismatch (e.g. missing the final layer norm the full model
  applies before the head) would train "successfully" to a wrong objective.

### IMPL-P3.2  Budget sweep runner
- Status: CODE DONE (`adapt/run_budget_sweep.py`, smoke only). Real run needs P2.2.
- Depends on: IMPL-P3.1
- Goal: Produce the full learning-curve dataset for RQ1/RQ2.
- Files to create / modify: `adapt/run_budget_sweep.py` (new).
- Inputs: IMPL-P3.1's trainer; held-out pool (random subsets per budget, via `asr_utils`'s
  seeded sampling); held-out test set.
- Outputs: `results/learning_curves.csv` with columns `method, dialect, budget_minutes, seed,
  wer, cer, n_test_utterances` — one row per (M1..M4 × {Chittagong, Rangpur} × {15,30,60,120} ×
  3 seeds), appended incrementally.
- Procedure:
  1. For each (method, dialect, budget, seed): sample a budget-minutes-worth subset of the
     held-out pool (seeded, reproducible), train via IMPL-P3.1, evaluate on the held-out test set,
     append a row.
  2. **Resume-safe:** before running a given (method, dialect, budget, seed) combination, check
     if that exact row already exists in `results/learning_curves.csv` and skip it if so.
  3. M4 (full fine-tune) only at budgets {60, 120} per the Part B spec — don't sweep it at every
     budget.
- Memory/compute notes: each individual run is small (per IMPL-P3.1); the *sweep* is what's
  expensive in wall-clock, not any single run — this is why resume-safety matters.
- Acceptance check: `results/learning_curves.csv` row count matches the expected grid size
  (3 methods × 2 dialects × 4 budgets × 3 seeds, plus M4's 2 dialects × 2 budgets × 3 seeds);
  spot check that WER decreases (non-strictly) with budget for at least M3 on Chittagong.
- Pitfalls: "minutes" must be converted to a clip count using actual per-clip durations from the
  `./cache/audio/index.csv` (IMPL-P1.1), not an assumed average duration.

### IMPL-P3.3  Plot + table generation
- Status: CODE DONE (`adapt/reporting.py`, smoke only).
- Depends on: IMPL-P3.2
- Goal: The thesis-ready figure and table for RQ1/RQ2.
- Files to create / modify: `reports/learning_curves.py` (new, generates files into `reports/`).
- Inputs: `results/learning_curves.csv`; `results/m0_zeroshot.csv` (IMPL-P1.5); the existing
  all-12 `checkpoints/final/region_report.csv` (for the upper-bound reference line).
- Outputs: `reports/fig_learning_curves.png` (or `.svg`), `reports/table_annotation_savings.csv`.
- Procedure:
  1. For each dialect, plot WER (y) vs. labelled minutes (x), one line per method, with
     `asr_utils.bootstrap_ci` error bands over the 3 seeds; add the M0 zero-shot and all-12
     upper-bound as horizontal dashed reference lines.
  2. Compute the annotation-savings table: for a target WER = midpoint between zero-shot and
     upper-bound, find the smallest budget at which each method's mean WER crosses that target
     (interpolate linearly between the two nearest measured budgets); report "did not reach
     target within 120 min" where applicable rather than extrapolating.
- Memory/compute notes: trivial (matplotlib/pandas only).
- Acceptance check: both output files exist; the figure has exactly one line per method per
  dialect and both reference lines are visible.
- Pitfalls: don't silently drop a (method, budget) cell with fewer than 3 completed seeds — report
  it with a visibly wider/dashed CI band or flag it in the table instead.

---

### IMPL-P4.1  Selection scores
- Status: CODE DONE (`adapt/selection_scores.py`, smoke only). `pyin` 2.4 s per clip at hop 512 **[measured]**. k-means k = 8 [proposed]. S3 rule: round-robin over clusters, highest entropy first inside each.
- Depends on: IMPL-P1.1, IMPL-P2.1
- Goal: Compute S1 (uncertainty), S2 (diversity), S3 (hybrid), S4 (optional, +F0) scores for every
  held-out-pool clip, usable both for active learning (Phase 4) and the inference-notebook
  confidence flag (IMPL-P5.2).
- Files to create / modify: `adapt/selection_scores.py` (new).
- Inputs: `./cache/features/*/logits.npy`, `pooled_l12.npy`/`pooled_l16.npy` (IMPL-P2.1);
  `./cache/audio/` (IMPL-P1.1, for S4's F0 computation).
- Outputs: `./cache/f0/{clip_id}.npy` (new, from `librosa.pyin`: mean F0, F0 range, F0 slope,
  voiced-frame ratio — 4 floats) for S4; `results/selection_scores_round0.csv` with columns
  `clip_id, entropy, cluster_id (from a k-means fit on pooled_l16), hybrid_score`.
- Procedure:
  1. **S1 entropy:** per-frame softmax entropy of `logits.npy`, averaged over frames (optionally
     weighted by the attention mask if padding is present in the cached logits — verify whether
     IMPL-P2.1's cached logits already have padding trimmed per-clip or are batch-padded; trim
     here if not already trimmed).
  2. **S2 diversity:** `sklearn.cluster.KMeans` (k chosen e.g. via a quick silhouette check,
     or fixed to a stated value — state whatever is chosen) on `pooled_l16` vectors across the
     held-out pool; cluster assignment per clip.
  3. **S3 hybrid:** rank within each cluster by entropy, interleave across clusters round-robin
     (concrete, reproducible combination rule — state it exactly in code comments).
  4. **S4 (optional):** `librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz
     ('C6'))` on each clip's waveform (from `./cache/audio/`), compute the 4 summary stats,
     append to the diversity feature vector before re-running k-means.
- Memory/compute notes: CPU-only; `pyin` is the slowest piece — cache its output per clip so it's
  computed once (`./cache/f0/`), not recomputed every active-learning round.
- Acceptance check: `results/selection_scores_round0.csv` has one row per held-out-pool clip;
  entropy values are non-negative and non-constant across clips (sanity that the score isn't
  degenerate); print the k-means cluster size distribution (no empty clusters).
- Pitfalls: entropy computed on raw logits instead of softmax probabilities is a straightforward
  but easy-to-make mistake — apply `softmax` explicitly before the entropy formula.

### IMPL-P4.2  Active-learning loop runner
- Status: CODE DONE (`adapt/run_active_learning.py`, smoke only). Rounds are 15, 15, 30, 60 minutes, to match the budget grid. S0 reuses the sweep's M3 subsets and run directories.
- Depends on: IMPL-P3.1, IMPL-P4.1
- Goal: Produce the RQ3 dataset — WER vs. labelled minutes under each selection strategy.
- Files to create / modify: `adapt/run_active_learning.py` (new).
- Inputs: IMPL-P3.1's trainer; IMPL-P4.1's scores (recomputed each round using the
  *current-round* adapted model's logits, not the frozen base-10 scores, for S1/S3 — state this
  explicitly since it's a design choice: "uncertainty" should reflect the model actually being
  adapted, not the zero-shot model).
- Outputs: `results/active_learning.csv` with columns `strategy, dialect, round, cumulative_minutes,
  seed, wer, cer`.
- Procedure:
  1. For each (strategy S0–S4, dialect, seed): start with an empty labelled set; in rounds of a
     fixed batch size (e.g. 15 minutes worth of clips per round, matching the Part B budget
     grid), select the next batch per the strategy, add to the labelled set, retrain the adapter
     (M3, since it's the best-capacity method from Phase 3 — state this choice; don't silently use
     a different method than Phase 3 concluded was best without saying so) from scratch on the
     cumulative labelled set (not incrementally fine-tuned round-over-round, to match Phase 3's
     "budget = total labelled minutes" definition), evaluate on held-out test, append a row,
     re-score the *remaining* pool for the next round's selection.
  2. **Resume-safe** the same way as IMPL-P3.2.
- Memory/compute notes: each round's retrain is as cheap as a single IMPL-P3.1 run; the loop is
  wall-clock-expensive only in aggregate (5 strategies × 2 dialects × 3 seeds × ~4 rounds).
- Acceptance check: `results/active_learning.csv` has the expected row count; for S0 (random) at
  a given cumulative-minutes value, its WER should be close to (not necessarily identical to, due
  to different seeding) the corresponding M3 row in `results/learning_curves.csv` at the matching
  budget — report any large discrepancy rather than silently accepting it, since it would indicate
  a bug in one of the two pipelines, not a real finding.
- Pitfalls: re-scoring the pool with a model that was *just* trained on part of that same pool
  risks optimistic uncertainty estimates for already-seen regions of the embedding space — make
  sure "remaining pool" strictly excludes already-labelled clips before re-scoring.

### IMPL-P4.3  Annotation-savings analysis
- Status: CODE DONE (`adapt/reporting.py`, smoke only).
- Depends on: IMPL-P4.2
- Goal: The RQ3 headline number(s).
- Files to create / modify: `reports/active_learning.py` (new).
- Inputs: `results/active_learning.csv`.
- Outputs: `reports/fig_active_learning.png`, `reports/table_al_savings.csv` (minutes needed per
  strategy to reach the same target WER used in IMPL-P3.3, for direct comparison against the
  random-selection learning curve).
- Procedure: same plotting/interpolation approach as IMPL-P3.3, one line per strategy instead of
  per method, same dialects.
- Memory/compute notes: trivial.
- Acceptance check: output files exist; the random strategy's (S0) curve in this figure is
  consistent with (not necessarily identical to) its row in `results/learning_curves.csv` for M3.
- Pitfalls: report a null result (S0 ≈ S1..S4) plainly if that's what the numbers show — see
  Part B §B.8 risk #2; don't round results toward a more flattering conclusion.

---

### IMPL-P5.1  S/D/I breakdown per method/budget
- Status: CODE DONE (`adapt/reporting.py`, smoke only). Uses `jiwer.process_words`.
- Depends on: IMPL-P3.2, IMPL-P4.2
- Goal: Extend Part A's substitution/deletion/insertion analysis to every Part B run, to check
  whether adaptation shrinks the *specific* error types identified in Part A (Kishoreganj
  deletions, Sylhet insertions — though note Chittagong/Rangpur are this phase's targets, so the
  relevant comparison is each dialect's *own* dominant error type from the Part A table:
  Chittagong substitutions, Rangpur deletions).
- Files to create / modify: `reports/sdi_breakdown.py` (new).
- Inputs: per-utterance predictions saved by IMPL-P3.2/IMPL-P4.2 runs (extend those scripts to
  save predictions, not just WER, if not already doing so — check before assuming the CSVs
  already contain hypothesis text).
- Outputs: `reports/table_sdi_breakdown.csv`: one row per (method/strategy, budget, dialect) with
  S%, D%, I% (same definition as Part A's existing S/D/I numbers — reuse that exact computation,
  likely via `jiwer`'s alignment output, not a re-derived approximation).
- Procedure: compute via `jiwer.process_words` (or equivalent alignment call — check the installed
  `jiwer` API directly rather than assuming a function name, since its `__version__` isn't exposed
  and the API may differ from the version implicitly used when Part A's original numbers were
  computed) per utterance, aggregate per group.
- Memory/compute notes: trivial, CPU-only.
- Acceptance check: for budget=0 (M0), the S/D/I split should be in the same ballpark as Part A's
  all-12-model numbers for the same dialect (not identical — different training data) — flag any
  wild divergence as a possible bug rather than reporting it uncritically.
- Pitfalls: confirm the exact `jiwer` alignment function available in this `.venv` before writing
  this script (don't assume `jiwer.compute_measures` exists under that name in every version).

### IMPL-P5.2  Inference notebook upgrade
- Status: DONE differently, as requested: new `bangla_asr_film_inference.ipynb`, and `regspeech12_inference.ipynb` is untouched. Decodes stitched logits once, so no text is stitched. Against real transcripts on ~128 s joined clips: WER 0.779 stitched, 0.780 whole-file. `REVIEW_ENTROPY=0.55` is uncalibrated.
- Depends on: IMPL-P4.1 (reuses the same entropy-scoring logic)
- Goal: Make the demo notebook handle long/real-world audio correctly and surface the
  confidence-flagging workflow described in Part B §B.7. **This step explicitly modifies
  `regspeech12_inference.ipynb`** — no other step does.
- Files to create / modify: `regspeech12_inference.ipynb` — specifically:
  - add a new subsection **"4b. Audio chunking"** right after the existing "## 4. Text
    normalization" section, with a function that splits long audio into ≤20 s windows with 1–2 s
    overlap (fixed-window chunking; Silero VAD is a nice-to-have, not required for this step's
    acceptance check — note it in the markdown as a possible future improvement rather than
    building it now, to keep this step scoped).
  - modify **"## 5. Single-file transcription"** to call the chunker for any file longer than
    20 s, decode each chunk, and stitch the normalized text back together (simple concatenation
    with the overlap region de-duplicated — state the exact stitching rule used, e.g. drop the
    last `overlap_s` seconds' worth of decoded text from all but the final chunk, or a stronger
    alignment-based stitch if time allows).
  - modify **"## 6. Batch transcription"** (`transcribe_folder` or equivalent) to (a) use
    `decoder.decode_batch` instead of per-item `decoder.decode` when `USE_KENLM_DECODING` is true,
    and (b) save the **normalized** transcription in its output, not only
    `transcription_raw` **[measured bug, confirmed present in the current notebook — the raw-only
    output is a real gap, not a hypothetical one]**.
  - add a per-segment confidence column (reusing IMPL-P4.1's entropy formula) to both the
    single-file and batch outputs, and print/flag segments above a stated entropy threshold as
    "needs review".
- Inputs: the current `regspeech12_inference.ipynb`; `checkpoints/final/` (or
  `checkpoints_base10/final/`, whichever the notebook is pointed at — keep this configurable, not
  hardcoded, since both will exist after Phase 1).
- Outputs: the modified notebook; no new files required, though an optional
  `reports/sample_flagged_segments.md` demonstrating the confidence flag on one of the `data/*.mp3`
  sample files is a good acceptance artifact.
- Memory/compute notes: inference-only, same constraints as the existing notebook (CPU-fallback
  already present per its Section 1 markdown).
- Acceptance check: run the notebook's example-usage cell (Section 7) on one of the long sample
  files in `./data/` (e.g. `sylheti 1.mp3`, which Part A §3-G already flagged as multi-minute and
  out-of-distribution for unchunked inference); confirm it completes without an attention-length
  error/OOM and produces both raw and normalized text plus at least one flagged low-confidence
  segment.
- Pitfalls: this is the one step that changes an existing, previously-reviewed notebook — keep the
  diff minimal and localized to the sections named above; don't restructure earlier sections while
  here.

---

### IMPL-P6.1  SD-FiLM controls on the new cache (C1/M/U/X)
- Status: TODO (not built).
- Depends on: IMPL-P2.1 (base-10 backbone); plus a separate all-12 cache only if the all-12 variant below is chosen
- Goal: Re-run Part D's C0/C1/M/U/X control set using the cached-feature pipeline built for
  Part B, rather than the original ad hoc approach, so SD-FiLM's own evaluation benefits from the
  same speed/resume infrastructure.
- Files to create / modify: `adapt/sdfilm_controls.py` (new).
- Inputs: `./cache/features/` (IMPL-P2.1, but note this was built from `checkpoints_base10`, not
  the original all-12 `checkpoints/final` — decide and state explicitly which backbone this
  control set runs against; if the intent is to reproduce Part D's *original* all-12 experiment,
  a **separate** feature cache from `checkpoints/final` is needed first, which is not currently in
  scope of Phase 2 as written — flag this explicitly rather than silently reusing the base-10
  cache for an all-12 claim).
- Decision (state it in the results file header): **default = base-10 backbone** (the Part B cache),
  so SD-FiLM is compared on the same footing as M0–M4. The all-12 variant (to reproduce Part D's
  original experiment) is optional and needs a separate cache from `checkpoints/final` (see §F.1).
  Add a `backbone` column (`base10` | `all12`) to every row.
- Outputs: `results/sdfilm_controls.csv` with one row per (C0, C1, M, U, X) × region × seed × backbone.
- Procedure: as specified in Part D §D.4 Step 4 — train C1/M/U/X per the existing recipe, using
  the cached-feature shortcut from IMPL-P2.1 where the backbone matches, else run a fresh cache
  pass against the correct backbone first.
- Memory/compute notes: same as IMPL-P3.1 (cached-feature training is cheap).
- Acceptance check: paired bootstrap 95% CI for (M − C1) computed and reported; does not include
  0 → supports the "conditioning causes the gain" claim; includes 0 → report as a negative result
  per Part D §D.6, not reframed as a win.
- Pitfalls: see Inputs above — don't conflate the base-10 backbone (Part B's object of study) with
  the all-12 backbone (Part D's original object of study); state which one every number in
  `results/sdfilm_controls.csv` refers to.

### IMPL-P6.2  B1/B2 simpler baselines + layer-placement ablation
- Status: TODO (not built).
- Depends on: IMPL-P2.1
- Goal: The review-feedback additions from Part D §D.4 — B1 (additive bias), B2 (FiLM shift-only),
  and an adapter-layer-placement ablation (8–15 vs 16–23 vs alternating).
- Files to create / modify: `adapt/sdfilm_baselines.py` (new).
- Inputs: same cache as IMPL-P6.1.
- Outputs: `results/sdfilm_baselines.csv` (B1, B2 rows alongside M2/M3 for comparison) and
  `results/sdfilm_layer_ablation.csv` (three layer-placement configurations, M3 architecture
  fixed).
- Procedure:
  1. **B1:** a single learned bias vector per dialect added once to the final hidden state before
     the CTC head (no bottleneck, no per-layer modulation) — the simplest possible dialect
     conditioning.
  2. **B2:** reuse `DialectFiLMAdapters` but fix `gamma` to 0 (only apply `beta`) — either by
     zeroing that half of the `film` layer's output post-hoc or by adding a `shift_only` flag to
     `dialect_adapters.py` (prefer adding the flag — cleaner than post-hoc zeroing — but this is a
     modification to `dialect_adapters.py`, note it explicitly as a deliberate, additive change,
     not a silent one).
  3. **Layer ablation:** instantiate `DialectFiLMAdapters(layers=range(8,16))` and an alternating
     set (e.g. `[8,10,12,14,16,18,20,22]`), holding bottleneck/`d_emb` fixed at the existing
     64/32, train each the same way as M3.
- Memory/compute notes: same cheap cached-feature training cost as IMPL-P3.1.
- Acceptance check: all four new configurations (B1, B2, two extra layer placements) train without
  error and produce a WER number; report whether 16–23 (the original choice) is in fact the best
  of the three layer placements, or state plainly if it isn't.
- Pitfalls: adding a `shift_only` flag to `dialect_adapters.py` changes a file Part D already
  treats as "already built" — keep the default behavior unchanged (`shift_only=False`) so M3's
  existing measured numbers (1,091,456 params, bit-identical-at-init) stay valid.