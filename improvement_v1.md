# RegSpeech12 Bangla Dialect ASR — Improvement Plan (v2)

Rewritten after analysing `regspeech12_asr_baseline_local.ipynb`, `regspeech12_inference.ipynb`,
the README, and the actual `checkpoints/final/predictions.csv` (2,132 test utterances).
Every claim below marked **[measured]** was computed from your files, not assumed.

---

## 1. Where you actually stand

| | Value |
|---|---|
| Your test WER / CER (KenLM, unicode-norm, no punct) | **0.6645 / 0.366** — already below BRDialect's 0.741 / 0.406 |
| Regions where you beat the published WER | 11 of 12 |
| Region where you are far *worse* | **Rangpur: 0.703 vs 0.473** (see §4.3) |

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
is serving 12 sound systems. That points at **dialect-aware acoustic modelling**, not at the LM
or at text cleanup.

---

## 2. Bugs / correctness issues to fix first

These are small but each one can silently invalidate a table in the thesis.

~~**KenLM on/off ablation is not an ablation.**~~ **Fixed** — `ctc_decode()` now checks
`cfg.USE_KENLM and decoder is not None` in `regspeech12_asr_baseline_local.ipynb`. Re-run Section 12
to get the real greedy-vs-KenLM number.

~~**Sort the label list for pyctcdecode.**~~ **Fixed** — the training notebook now sorts
`vocab_list` by token id, matching the inference notebook.

~~**No best-model selection.**~~ **Fixed** — `SAVE_STEPS` is now 500 (matches `EVAL_STEPS`), and
the trainer args add `load_best_model_at_end=True`, `metric_for_best_model="wer"`,
`greater_is_better=False`, plus `EarlyStoppingCallback(early_stopping_patience=3)` on both the CTC
and seq2seq trainers.

~~**Last cell escape bug.**~~ **Fixed** — `transcribe("data\cumilla-1.mp3")` → `transcribe("data/cumilla-1.mp3")`.

1. **Dead vocabulary slots.** The tokenizer reports 66 base tokens but the model has 68
   (`<unk>`/`<pad>` exist in `vocab.json` *and* get re-added). Harmless to accuracy but it causes
   pyctcdecode's "entries of length > 1" warning; build the vocab without those two and let the
   tokenizer add them.
2. **EDA hours are mislabeled.** "train ≈ 9.35 h" is the sum of the 2,000 *sampled* clips, while
   valid/test (2,132 clips) show ≈10 h because they were fully covered. Scale by `N/n`
   (train is really ≈ 80 h). Your per-region hours table has the same issue; use it only for
   proportions.
3. **README is stale:** says `USE_KENLM` defaults to `False` and kenlm is excluded locally
   (the notebook now builds it via vcpkg and defaults to `True`), names the notebook
   `regspeech12_asr_baseline.ipynb`, and lists `SAVE_STEPS=500` (config uses 100).
4. **Do not trust per-region deltas for small regions.** Noakhali has 28 test clips and Comilla
   32, so their per-region WER is very noisy (expect a wide bootstrap CI). Report CIs, and base
   per-dialect conclusions on the larger regions (Sylhet 762, Kishoreganj 205, Narail 186,
   Chittagong 176) or on pooled groups.

---

## 3. Cheap wins (no new research, real gains)

Ordered by value ÷ effort.

| # | Change | Why it's worth it |
|---|---|---|
| A | **Cache logits once**: run the model over val+test, save fp16 `.npy`. All decoding experiments (α/β, LM variants, greedy vs beam) then become CPU-only and take minutes. Right now every ablation re-runs the GPU forward pass. | Unlocks everything in §3-B and the novelty's LM evaluation |
| B | **Tune LM α/β/beam on *validation* logits** with a grid (α∈{0.2…1.0}, β∈{0…3}) using `decoder.reset_params(alpha=, beta=)` + `decode_batch`. Tune on val, report on test. *(The old doc cited `calibrate_alpha_beta()`; that method does not exist in your installed pyctcdecode — I grepped the source. Only `reset_params` and `decode_batch` exist.)* | Untuned α=0.5/β=1.5 are guesses, so there is likely some free gain (size unknown until measured); also gives the missing greedy-vs-KenLM number |
| C | **Temperature-sample dialects**: sample dialect *d* with probability ∝ n_d^0.5 (override `Trainer._get_train_sampler`). Sylhet is ~41 % of data, Noakhali/Comilla ~1.3 % each. | Standard multilingual-ASR trick; directly targets the imbalance |
| D | **SpecAugment + speed perturbation (0.9/1.0/1.1)** in the collator. Set `mask_time_prob`, `mask_time_length`, `layerdrop` explicitly in `from_pretrained` (print `model.config` to see what the checkpoint actually uses). | Cheapest regulariser for 80 h of data |
| E | `group_by_length=True`, eval batch size ≥ 8 with `torch.autocast`, sort test set by length. Eval currently uses the *training* batch size of 2. | Several-× faster eval/training |
| F | Convert `5gram.arpa` → binary with `build_binary` (you already have it). | Faster load, lower RAM |
| G | **Inference notebook:** chunk long audio at ≤ 20 s (Silero VAD or fixed windows with 1–2 s overlap) — training clips average ≈ 17 s and wav2vec2 attention is quadratic, so the multi-minute `sylheti`/`ctg` mp3s are out-of-distribution *and* a memory risk. `transcribe_folder` also drops the normalized text (only saves `transcription_raw`). Use `decode_batch` instead of per-item `decode`. | Makes the demo robust and honest |

---

## 4. The novelty: **Soft-Dialect FiLM Adapters** (SD-FiLM)

### 4.1 One-sentence pitch

> Predict a *soft* dialect posterior from the audio, turn it into a dialect embedding, and use it
> to FiLM-modulate small bottleneck adapters in the top layers of a frozen, already-fine-tuned
> wav2vec2 — one shared model that adapts its acoustic processing per dialect, with a built-in
> graceful fallback when the dialect is uncertain.

### 4.2 Why this is the right idea *for your data* (and not the ones in the old list)

- **Not 12 separate LoRA adapters** (old #4): Noakhali has 222 train clips (≈1 h), Comilla 254.
  Independent adapters would be starved. A shared adapter whose behaviour is steered by a
  *low-dimensional embedding* shares statistical strength across all 12.
- **Not hard routing / MoE**: a wrong dialect guess would send the utterance to the wrong expert.
  The soft mixture `z = p @ E` means an uncertain posterior produces an intermediate, safe
  embedding. This is the main design decision to defend in the thesis.
- **Fits 8 GB**: backbone frozen, ~**1.09 M** trainable params (I measured this on your
  checkpoint), no optimizer state for 315 M weights, and only the top layers store activations.
- **Targets the measured failure**: acoustic substitutions + dialect-specific deletion/insertion
  behaviour, not vocabulary.
- **Honest scope:** accent/dialect-conditioned adapters exist for English accents and Mandarin
  dialects. The contribution here is applying and rigorously evaluating the idea on Bangla
  regional dialects (RegSpeech12), with the soft-posterior design and the controls below. Do a
  short literature check before wording the claim as "first"; write "to our knowledge, not
  previously evaluated on RegSpeech12".

### 4.3 What's already built

[dialect_adapters.py](dialect_adapters.py) — `DialectFiLMAdapters`. **Tested against your
`checkpoints/final`** on CPU:

| Check | Result |
|---|---|
| Output identical to your checkpoint at init (conditioned and unconditioned) | max abs diff **0.0** |
| Trainable params (adapters on layers 16–23, bottleneck 64, emb 32) | **1,091,456**; backbone trainable = 0 |
| Gradients reach dialect embeddings; none reach the backbone | yes / no |
| Changing the dialect changes the logits (after perturbing the zero-init) | yes |

Mechanism per adapted layer *k*: `h ← h + Up_k( GELU(Down_k h) ⊙ (1+γ_k(z)) + β_k(z) )`,
with `(γ_k, β_k) = Linear_k(z)` and `z = p @ E`. Passing `p=None` gives `z=0`, i.e. the
**same module, same parameter count, no dialect information** — which is the control you need.

### 4.4 Pipeline (4 steps, all in the existing notebook environment)

**Step 1 — Dialect posterior (cheap, do this first; it's also the go/no-go test).**
Run the frozen fine-tuned model once over train/val/test with `output_hidden_states=True`,
mean-pool a middle layer (try 12 and 16) with the attention mask, cache as `.npy`.
Fit multinomial logistic regression → `p(d|x)`. For **train** use 5-fold *out-of-fold*
`predict_proba` so the adapters are trained on posteriors with realistic noise, matching
test-time conditions.

> **Go/no-go:** if test dialect-ID accuracy is < ~75 %, conditioning on predicted posteriors
> won't help — stop and fall back to §5 only. (Caveat: if the corpus split leaks speakers across
> train/test, accuracy is inflated; see §6 check #1.)

**Step 2 — Train only the adapters, from your `final` checkpoint.**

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
Combine with §3-C (dialect temperature sampling) here.

**Step 3 — Decode.** Cache the new logits; decode with the tuned KenLM from §3-B.

**Step 4 — Report with controls (this is what makes it a result, not a demo):**

| ID | System | Isolates |
|---|---|---|
| C0 | Your current `final` | baseline |
| C1 | Same adapters, trained same steps, **`p=None`** (no dialect info) | "just more capacity / more training" — **the key control** |
| **M** | Adapters conditioned on **predicted** posterior | the real method |
| U | Adapters conditioned on **oracle one-hot** label | ceiling: how much a perfect dialect-ID would give |
| X | Adapters given a **shuffled/wrong** dialect label at test | sanity: the model must get *worse*, proving it uses the signal |

**Claim you can make** if M < C1 on paired bootstrap (1,000 resamples of test utterances,
95 % CI excluding 0): *dialect conditioning, not extra capacity, causes the gain.*
Report overall and per-region, plus S/D/I breakdown — a good outcome is Kishoreganj deletions
and Sylhet insertions both shrinking.

### 4.5 Free secondary results from the same pipeline

- **Dialect similarity map (replaces old #8, which needed 12 full trainings):** the dialect
  classifier's confusion matrix / posterior overlap *is* a model-derived dialect-distance matrix.
  Cluster it (dendrogram) and compare with geography (Sylhet–Habiganj, Noakhali–Comilla,
  Chittagong–Sandwip are the expected neighbours). Cheap and thesis-friendly.
- **Uncertainty gating:** plot WER vs. posterior max-probability. If low-confidence utterances do
  no worse than C1, the soft-mixture design is validated.
- **Few-shot new dialect (stretch):** hold one small dialect (e.g. Noakhali) out of the
  *adapter* training, then fine-tune only its embedding row (`E[d]`, 32 numbers) on 10/50/100
  clips. A 32-parameter adaptation is a clean, memorable result if it works.

### 4.6 Risks, stated up front

- Predicted-dialect gain could be small if dialect-ID relies on speaker/session cues rather than
  dialect (see §6). The U (oracle) row tells you whether the ceiling is even worth chasing.
- If M ≈ C1, that is still a publishable negative result *because* of the oracle/shuffle controls
  (it would show a single model is already implicitly dialect-aware).
- Gains will likely concentrate in the large dialects (Sylhet n=762); small-region claims need CIs.

---

## 5. Analyses worth running regardless (cheap, mostly CPU, use `predictions.csv`)

1. **Per-region S/D/I table** (already computed above — include it; it's the most informative
   table in the thesis so far).
2. **Top substitution pairs per dialect** with the folding-table share (shows which errors are
   orthographic vs. phonetic). Mention the spelling-noise floor (≤3 WER points) so reviewers
   can't dismiss your WER as "label noise".
3. **Rangpur investigation (the anomaly):** you beat the published number everywhere except
   Rangpur (0.703 vs 0.473, +0.23). Its OOV rate is among the highest (12.2 %) and deletions are
   17.8 %; the worst utterances (WER ≈ 1.0) are heavy Rangpuri (`কতা`, `এলা`, `দেহি`) where the
   hypothesis is unrelated. Check: Rangpur's true train hours (the 0.53 h in the EDA is the 2,000-clip sample, so ≈4–5 h after scaling), clip SNR, and whether the
   published system used a different protocol for that region. Either it is a genuine weakness
   of your model (a good thesis finding) or a protocol difference (worth a footnote).
4. Bootstrap CIs for all headline numbers (§2.8).

---

## 6. Validity checks to do before you trust any dialect conclusion

1. **Speaker/session leakage.** The split is a stratified random 80/10/10 over utterances
   (identical region counts in valid and test). If utterances from the same recording appear in
   train and test, then (a) WER is optimistic, and (b) dialect-ID can cheat via speaker/channel.
   Quick checks: duplicate or near-duplicate transcripts across splits, shared named entities
   (e.g. the same names recurring in `train` and `test`), and nearest-neighbour speaker
   similarity. *I have not run these; they are the most important unchecked risk.*
2. Whether the corpus provides a speaker/session ID anywhere. If not, state the limitation.

---

## 7. What I cut or changed from the old list, and why

| Old item | Decision | Reason |
|---|---|---|
| #1 Finish training | Folded into §2.5 (best-checkpoint + early stopping) | Your call; partial runs are fine for testing |
| #2 Deep error analysis | **Kept, now grounded** (§1, §5) with measured numbers | Strongest cheap contribution |
| #3 Augmentation | Kept as cheap win (§3-C, D); dropped MUSAN noise mixing | Corpus is conversational phone-style audio; speed-perturb + SpecAugment first |
| #4 12 dialect LoRAs / MoE | **Replaced by SD-FiLM** (§4) | Tiny regions can't train their own adapters; hard routing is brittle |
| #5 Bigger models (large-v3, MMS-1B) | Deprioritised | Do not fit comfortably for full fine-tuning on 8 GB; `facebook/mms-300m` (same size class as your model) is the realistic comparison if you want one |
| #6 LM enhancement | Reduced to α/β tuning (§3-B); external corpora / neural rescoring optional | Measured OOV is low and dialect-only vocab is a small slice. Note BanglaBERT is an encoder (ELECTRA), not a causal LM, so it can't directly rescore beams |
| #7 `calibrate_alpha_beta()` | **Corrected** | That function does not exist in your pyctcdecode |
| #8 Leave-one-dialect-out ×12 | **Replaced** by the classifier-derived similarity map + few-shot embedding (§4.5) | 12 full trainings are infeasible on an 8 GB laptop GPU |
| #9 `<>` marker problem | **Removed** | Already stripped; WER identical with/without (measured) |
| #9 Denoising / SNR | Kept only as an input to the Rangpur check | |
| #10 BERTScore / human eval | Optional | Needs a Bangla encoder and annotators; low priority |
| #11 Stats + multi-seed | Kept as **bootstrap CIs + paired bootstrap** (§4.4); multi-seed only for C1 vs M if time | Adapters train fast enough for 3 seeds; the backbone doesn't |
| #12 Narrative | Rewritten below | |
| Phonology claims (e.g. "Chittagong /r/→/ɹ/") | Don't cite without a dialectology source | These were illustrative, not verified |

---

## 8. Suggested research questions and contributions

- **RQ1** What kinds of errors does a fine-tuned Bangla ASR make per dialect? → S/D/I profile,
  OOV and spelling-noise floor (§1, §5).
- **RQ2** Does soft dialect conditioning beat an equal-capacity unconditioned adapter? → C1 vs M (§4.4).
- **RQ3** How much would perfect dialect knowledge help, and how does the model's own
  dialect space relate to geography? → U row, similarity dendrogram (§4.4–4.5).

Contributions: (1) a measured error-structure analysis of 12 Bangla dialects; (2) SD-FiLM, a
~1 M-parameter, 8 GB-friendly dialect-conditioning method with oracle/shuffle/no-condition
controls; (3) a model-derived dialect similarity map.

---

## 9. Order of work

1. §2 fixes 1, 5 (30 min) → re-run greedy vs KenLM → you finally have the real KenLM gain.
2. §3-A cache logits; §3-B tune α/β on val.
3. §6 leakage checks (quick, decides how much to trust everything else).
4. §4.4 Step 1: dialect-ID accuracy → go/no-go.
5. §4.4 Steps 2–4: train C1 and M (then U and X are free — evaluation only).
6. §5 analyses + §4.5 similarity map; write up.