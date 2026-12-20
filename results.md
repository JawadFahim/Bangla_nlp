# Bangla ASR — Thesis Results Log

Running record of every measured result from `bangla_asr_film_local.ipynb` (the data-efficient
adaptation study, `improvement.md` Parts B and F). Each stage gets one entry, logged when that
stage's `RUN_*` flag actually completes on real data. Smoke-test numbers never go in this file.

Reference ceiling, from the all-12 model (`checkpoints/final/region_report.csv`, `improvement.md`
§A.1, measured 2026-10-31): test WER 0.6645 / CER 0.3662 overall; Chittagong 0.7961, Rangpur 0.7034.
That model has seen the held-out dialects, so it's an upper bound only, never a fair comparison.

---

## Stage 5 — Base-10 training (IMPL-P1.4)

**Date:** 2026-11-03
**Config:** `ai4bharat/indicwav2vec_v1_bengali`, `BATCH_SIZE=2, GRAD_ACCUM=16`, 15 epochs, full
schedule (no early stop triggered) — `checkpoints_base10/final/`.
**Result:** best valid WER **0.7122** (eval_loss 1.5771), mean 12.2 s/optimizer step over the
final 437 steps.

## Stage 6 — Base-10 eval + M0 (IMPL-P1.5)

**Date:** 2026-11-03

Base-10 model on its own 10 training dialects (test split):

| region      | n   | WER      | CER      |
|-------------|-----|----------|----------|
| Comilla     | 32  | 0.4207   | 0.1622   |
| Tangail     | 127 | 0.4309   | 0.1639   |
| Habiganj    | 117 | 0.5197   | 0.2348   |
| Narail      | 186 | 0.6055   | 0.3134   |
| Narsingdi   | 137 | 0.6135   | 0.3281   |
| **OVERALL** | 1826| **0.6386**| **0.3571**|
| Sylhet      | 762 | 0.6492   | 0.3764   |
| Barishal    | 101 | 0.6534   | 0.3712   |
| Sandwip     | 131 | 0.7577   | 0.4390   |
| Noakhali    | 28  | 0.7675   | 0.4682   |
| Kishoreganj | 205 | 0.8012   | 0.5146   |

**M0 — zero-shot on held-out test (Chittagong + Rangpur):**

| region      | n   | WER      | CER      |
|-------------|-----|----------|----------|
| Rangpur     | 130 | 0.7621   | 0.4423   |
| **OVERALL** | 306 | **0.8215**| **0.4844**|
| Chittagong  | 176 | 0.8629   | 0.5130   |

M0 is worse than the all-12 model on the same two dialects (Rangpur 0.7034, Chittagong 0.7961) as
expected — base-10 has never seen them, all-12 has. This confirms M0 is a valid zero-shot floor
for every later learning curve.

## Stage 7 — Feature cache + hard gate (IMPL-P2.1)

*Not run yet.*

## Stage 8 — Adapter pre-training (IMPL-P2.2)

*Not run yet.*

## Stage 9 — Pipeline sanity check (IMPL-P3.1)

*Not run yet.*

## Stage 10 — Budget sweep / learning curves (IMPL-P3.2)

*Not run yet.*

## Stage 11/12 — Active learning (IMPL-P4.1, P4.2)

*Not run yet.*

---

# Template for the next entry

Copy this block, fill it in, and replace the matching "*Not run yet.*" placeholder above when a
stage finishes on real data (not a smoke run). Keep oracle-conditioning notes (M1, M3) and small-n
warnings (bootstrap CI, not raw deltas) wherever they apply — see `improvement.md` Part A.2 and the
README's "Dos and don'ts".

```markdown
## Stage <N> — <name> (IMPL-<ref>)

**Date:** YYYY-MM-DD
**Config / flags:** <RUN_* flag(s) used, CONFIG/protocol values worth recording>
**Run time:** <measured wall-clock, s/step or s/update if relevant>

**Result:**

| method | dialect | budget (min) | seed | WER | CER | n |
|---|---|---|---|---|---|---|
| | | | | | | |

**Notes:**
- <oracle-conditioning reminder for M1/M3, if applicable>
- <small-n caveat, if any region/dialect has few test clips>
- <anything that surprised you, or contradicts an earlier assumption>
```
