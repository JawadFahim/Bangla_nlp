# A guided explanation of my Bangla dialect speech recognition thesis

**Purpose.** This is a plain-language account of what I tried, what the code now does, what has actually been measured, and where the work stopped. It is written for a supervisor discussion. **WER** means word error rate and **CER** means character error rate; lower numbers are better. A WER of 0.82 means roughly 82 word errors for every 100 reference words, counting substitutions, deletions, and insertions. It does **not** mean that 82% of recordings failed completely.

**Current evidence boundary.** The original 12-dialect baseline, the later 10-dialect model, and the zero-shot evaluation have measured results. The feature cache also completed and passed a numerical check. The next stage, shared adapter pretraining, was interrupted after 400 updates. There is no completed adapter model or measured learning curve for a newly adapted dialect yet. Some status sentences in [HANDOUT.md](HANDOUT.md), [improvement.md](improvement.md), and [results.md](results.md) predate the latest notebook run; the interrupted notebook output and saved files are used for the current status below.

## 1. The problem I began with

I want a computer to turn spoken Bangla from different regions into written text. This is **automatic speech recognition**, or ASR. Regional speech creates a particular difficulty: a word may be pronounced differently from the form the system heard most often during training. A single model can perform well on average and still make many mistakes for one region.

The first, modest question was: **Can I reproduce and improve a published result on the RegSpeech12 dataset?** The later thesis question became more practical: **If a dialect was absent from training, how much labelled speech would be needed to add it, and which recordings should be labelled first?**

These are different experiments. The first uses all 12 dialects during training. The second deliberately withholds two dialects and treats them as stand-ins for future, unseen dialects. Chittagong and Rangpur are known dialects in this dataset, so “unseen” here means **unseen by the base-10 training process**, not a dialect absent from the whole corpus.

## 2. The dataset, slowly

RegSpeech12 contains **21,313 audio clips** from 12 named regions. The supplied split is 17,049 training clips, 2,132 validation clips, and 2,132 test clips, approximately 80% / 10% / 10%. The dataset is described as about 100 hours of speech. The files are WAV recordings under `train/`, `valid/`, and `test/`. Matching `train.xlsx`, `valid.xlsx`, and `test.xlsx` sheets contain a filename and its Bengali transcript. The region is read from a filename such as `train_chittagong_0001.wav`; it is not a separate spreadsheet column. [HANDOUT.md](HANDOUT.md) records the verified layout, and [scripts/build_audio_index.py](scripts/build_audio_index.py) checks the local files and records their durations.

Here is what a single supervised example means:

```text
audio recording  →  spoken sentence
spreadsheet row  →  the sentence written by an annotator
model task       →  predict that written sentence from the recording
```

The **training** portion teaches the model. **Validation** helps choose settings and decide when to stop. **Test** is kept for final reporting. Keeping those roles separate is central to the later experiment.

The corpus is uneven across regions. For example, Sylhet contributes 762 of the 2,132 test clips, while Comilla contributes 32 and Noakhali 28. A whole-corpus score therefore reflects large regions more strongly. I need both an overall score and per-region scores, and should attach uncertainty intervals to claims about small regions. [improvement.md](improvement.md) explains this imbalance and the intended reporting rule.

## 3. The original idea and first implementation

The earlier baseline notebooks offered two possible model tracks: a wav2vec2/IndicWav2Vec model with CTC decoding, and a Whisper sequence-to-sequence track. The **measured result discussed in this guide is from the IndicWav2Vec Bengali CTC track**; it should not be read as a measured comparison of both tracks. The local baseline notebook is [regspeech12_asr_baseline_local.ipynb](regspeech12_asr_baseline_local.ipynb).

The procedure was:

1. Read each recording and its reference transcript.
2. Start from `ai4bharat/indicwav2vec_v1_bengali`, a pretrained Bengali speech model, and fine-tune it on RegSpeech12 training audio.
3. Convert the model's frame-by-frame character scores into text. A 5-gram **KenLM** language model helps choose plausible word sequences during beam-search decoding.
4. Normalize Bengali Unicode and remove punctuation consistently before comparing predictions with references.
5. Count word and character errors on the held-back test split.

In simple terms, the acoustic model asks *“What sounds or characters are present?”* and the language model asks *“Which sequence is plausible Bengali?”* Both parts affect the final transcript. The shared normalization and scoring functions now live in [asr_utils.py](asr_utils.py). That file also reproduces the original baseline score from the historical predictions file when that file is available.

### What the first result showed

The recorded all-12 test result was **WER 0.6645 and CER 0.3662**. The project's comparison table reports **0.741 WER and 0.406 CER** for BRDialect. This was a useful baseline: it showed that the pipeline could produce a competitive overall score before inventing a new adaptation method. The project records a better WER than that published comparison in **11 of the 12 regions**. The numbers and region table are in [improvement.md](improvement.md), Part A, and the original baseline handout in [HANDOUT.md](HANDOUT.md).

![Bar chart comparing the recorded published BRDialect WER and CER with the all-12 thesis baseline. Both error rates are lower for the thesis baseline.](reports/guide_figures/baseline_comparison.png)

*Figure 1. Lower bars mean fewer errors. This is a comparison on the original 12-dialect task. It is not evidence that the later unseen-dialect adaptation worked.*

One caution: the historical all-12 checkpoint and its `predictions.csv` are referred to in the older notes, but I did not find that checkpoint under `checkpoints/final/` in the present workspace. The recorded numbers remain in the project documents; restoring the original prediction artifact would make independent reproduction easier.

## 4. Why the thesis question changed

The overall result hid a more interesting problem. Rangpur was **worse** than the published region score: 0.7034 versus 0.473 WER. Chittagong also remained hard, with 0.7961 WER in the all-12 result. The error analysis in [improvement_v1.md](improvement_v1.md) and [improvement.md](improvement.md) found that different dialects failed in different ways:

- **Chittagong — substitutions:** 62% of reference words were reported as substitutions. The system often heard speech but wrote the wrong word.
- **Kishoreganj, Noakhali, and Sandwip — deletions:** about 24%, 22%, and 20%. The system often left words out.
- **Sylhet — insertions:** 13.6%, higher than the other regions reported there. The system sometimes added words that were not spoken.
- **Vocabulary:** the test-word out-of-vocabulary rate was 5.6% to 15.7% by region. Unknown written words alone did not explain the errors.

The spelling analysis found some inconsistent written forms, but even an aggressive spelling fold changed overall WER only from 0.6645 to 0.6365. That is a useful limit on what text cleanup alone might accomplish; it does not prove every remaining error is acoustic. Together, these observations suggested studying dialect-specific sounds and the **cost of obtaining labelled audio** for a new dialect.

The plan evolved in two steps. [improvement_v1.md](improvement_v1.md) centred on **Soft-Dialect FiLM adapters**, a small trainable module that can adjust a frozen speech model by dialect. The later [improvement.md](improvement.md), version 3.3, made **data-efficient adaptation to unseen dialects** the primary study. The adapter became one of several methods to compare, alongside active selection of which recordings to label. That change made the thesis question measurable in *minutes of labelled speech*, rather than only in model architecture.

The project notes give this short sequence of milestones:

- **August 2026:** The corpus layout was checked and the original baseline notebook was prepared. The early handout still described training as unfinished.
- **By late October 2026:** The all-12 CTC baseline had a recorded test result, and its dialect-by-dialect errors were analysed.
- **28–31 October 2026:** The improvement plan moved from an adapter-centred idea to the held-out-dialect, labelled-minute study; the new notebook and supporting modules began to implement it.
- **3 November 2026:** The base-10 model and M0 zero-shot test were completed and logged.
- **Later notebook execution, date not logged here:** The held-out feature cache passed its check; shared adapter pretraining reached update 400 and was interrupted.

## 5. How I made an “unseen dialect” test inside this dataset

For the new experiment I selected **Chittagong** as the primary held-out dialect and **Rangpur** as the secondary one. I excluded both from the base model's training and validation data. This produced the following six views of the existing corpus; [scripts/make_heldout_split.py](scripts/make_heldout_split.py) creates them from the audio index.

- **Base-10 training:** 14,606 clips, 68.65 hours. These teach the model the other ten dialects.
- **Base-10 validation:** 1,826 clips, 8.69 hours. These help select the base model during training.
- **Base-10 test:** 1,826 clips, 8.71 hours. These check performance on the ten familiar dialects.
- **Held-out training pool:** 2,443 Chittagong and Rangpur clips, 11.41 hours. These are available for later simulated labelling.
- **Held-out validation:** 306 clips, 1.42 hours. These are for adaptation settings and early stopping.
- **Held-out test:** 306 clips, 1.38 hours. These are for final reporting only.

```mermaid
flowchart TD
    A[Original RegSpeech12: 12 dialects] --> B[Ten base dialects]
    A --> C[Chittagong and Rangpur held out]
    B --> D[Train base-10 speech model]
    B --> E[Build base-10 vocabulary and 5-gram KenLM]
    C --> F[Training pool: reveal only selected transcripts later]
    C --> G[Validation: choose settings and stop point]
    C --> H[Test: final reporting only]
    D --> I[Zero-shot M0: test before adaptation]
    E --> I
    F --> J[Planned: adapt with 15 to 120 labelled minutes]
    G --> J
    J --> K[Planned: compare methods on held-out test]
    H --> K
```

*Figure 2. “Held out” applies to the base model. The pool's transcripts already exist in RegSpeech12. In the proposed active-learning study, the code would hide them until it selects a clip, simulating an annotator rather than collecting new labels from people.*

The base-10 character vocabulary and 5-gram language model were built only from the ten base dialects' training transcripts. [scripts/build_base10_kenlm.py](scripts/build_base10_kenlm.py) checked that none of **8,248 words found only in the held-out training pool** entered the language model. This matters because allowing target-dialect text into the decoder would weaken the “unseen” claim. [scripts/leakage_check.py](scripts/leakage_check.py) found zero exact or near-duplicate transcripts across the original split pairs at its chosen threshold. That check cannot prove speaker independence: the manifests have no speaker or recording-session identifier. Its output is [reports/leakage_report.md](reports/leakage_report.md).

## 6. What was implemented and what each file does

The new training notebook, [bangla_asr_film_local.ipynb](bangla_asr_film_local.ipynb), acts as a readable sequence of stages. It calls Python modules for the heavier work. The notebook has switches such as `RUN_TRAIN_BASE10`, `RUN_CACHE_FEATURES`, `RUN_PRETRAIN`, `RUN_SWEEP`, and `RUN_ACTIVE_LEARNING`; setting a stage's switch runs that stage. [configs/heldout.json](configs/heldout.json) records the target dialects, while [configs/protocol.json](configs/protocol.json) records budgets, seeds, adapter settings, and the planned training rule.

- [asr_utils.py](asr_utils.py) reads audio and manifests, normalizes Bangla text, decodes predictions, calculates WER/CER, and reports by region.
- [scripts/build_audio_index.py](scripts/build_audio_index.py) and [scripts/make_heldout_split.py](scripts/make_heldout_split.py) verify clips and durations, then create the six base/held-out views.
- [scripts/build_base10_kenlm.py](scripts/build_base10_kenlm.py) and [scripts/leakage_check.py](scripts/leakage_check.py) build a decoder without target-dialect text and check transcript overlap.
- [adapt/base10.py](adapt/base10.py) trains the ten-dialect speech model and evaluates the zero-shot starting point.
- [scripts/cache_features.py](scripts/cache_features.py) and [adapt/tail.py](adapt/tail.py) save internal features and rerun only later layers during adaptation; they check that the shortened path reproduces the full model.
- [dialect_adapters.py](dialect_adapters.py) and [adapt/pretrain_base10.py](adapt/pretrain_base10.py) define and pretrain the small dialect-aware modules.
- [adapt/train_on_cache.py](adapt/train_on_cache.py), [adapt/run_budget_sweep.py](adapt/run_budget_sweep.py), and [adapt/run_active_learning.py](adapt/run_active_learning.py) implement the planned methods, labelled-minute comparison, and simulated selection rounds.
- [bangla_asr_film_inference.ipynb](bangla_asr_film_inference.ipynb) transcribes files, divides long audio into overlapping windows, and flags uncertain segments for review.

The inference notebook can load a saved backbone and optionally a **saved** adapter run. It has code for 20-second windows with 2-second overlap and a review flag based on prediction uncertainty. The review threshold is a starting setting, not a calibrated guarantee that all errors are caught. Since no adapter run has completed, its adapter option is still a prepared path rather than a demonstrated adapted system.

## 7. Results from the new, fairer starting point

The base-10 model completed **15 epochs** on the ten base dialects. The best validation WER recorded was **0.7122**. On the ten familiar dialects' test clips it achieved **0.6386 WER / 0.3571 CER**. That score has a *different test population* from the all-12 overall score, so comparing 0.6386 directly with 0.6645 would be misleading. The completed training run and per-region measurements are logged in [results.md](results.md) and [checkpoints_base10/final/region_report_10dialect.csv](checkpoints_base10/final/region_report_10dialect.csv).

Before showing the base-10 model any Chittagong or Rangpur training labels, I tested it on the held-out test set. This is method **M0**, the zero-shot starting point:

- **Chittagong, 176 test clips:** M0 WER **0.8629**; all-12 reference WER **0.7961**.
- **Rangpur, 130 test clips:** M0 WER **0.7621**; all-12 reference WER **0.7034**.
- **Both held-out dialects together, 306 clips:** M0 WER **0.8215**. A pooled all-12 reference for exactly these 306 clips was not calculated here.

![Two grouped bar pairs showing Chittagong and Rangpur word error rates. The base-10 zero-shot model has higher error in each dialect than the all-12 reference model.](reports/guide_figures/unseen_zero_shot.png)

*Figure 3. The all-12 model had seen both target dialects during its training; it is a context reference, not a fair competitor for M0. The real future comparison would hold the base-10 model fixed and vary only the selected minutes and adaptation method.*

M0 matters even though it is poor. It tells me where adaptation starts. Any claimed improvement from 15, 30, 60, or 120 minutes must be measured against this same zero-shot system on the same held-out test clips, after choosing settings on held-out validation.

## 8. The improvement method, explained without the mathematics first

The base speech model is large. Re-training all of it every time a new dialect appears is costly on this laptop. The plan therefore freezes the base model and trains a much smaller **adapter** in its upper layers. Think of the base model as the main listener and the adapter as a small set of adjustable controls near the end of listening. [dialect_adapters.py](dialect_adapters.py) attaches these controls to encoder layers 16 through 23.

The **FiLM** part lets dialect information adjust those controls. A dialect can be represented as a probability mixture rather than one hard choice. The code forms a weighted dialect embedding from that mixture, then uses it to scale and shift the adapter's internal values. This was the first novelty proposed in [improvement_v1.md](improvement_v1.md). For a truly new dialect, the method can add a small new embedding row. In the planned Chittagong/Rangpur adaptation comparison, M1 and M3 are *given the target dialect identity*. They are **oracle-conditioned**; the study has not shown that an automatic classifier can identify an unseen dialect.

```mermaid
flowchart LR
    A[Speech recording] --> B[Frozen base-10 model]
    B --> C[Upper-layer speech features]
    D[Known target dialect during adaptation] --> E[Small dialect embedding]
    E --> F[FiLM scaling and shifting]
    C --> G[Small adapter in layers 16 to 23]
    F --> G
    G --> H[Character scores]
    H --> I[CTC decoding with base-10 KenLM]
    I --> J[Transcript]
```

*Figure 4. The backbone stays fixed for the adapter methods. The dialect signal changes the small adapter. A deployment version that predicts dialect automatically is a separate, still-unfinished test.*

The planned comparison uses the **same data budgets and validation rule** for each method. Each method is listed separately so its status stays easy to read:

- **M0 — no adaptation.** Use the base-10 model as it is. **Measured** on the held-out test set.
- **M1 — new dialect embedding only.** Train 32 numbers while using pretrained shared adapters. Code prepared; no real adaptation result.
- **M2 — ordinary adapters.** Train small adapters without dialect information. Code prepared; no real adaptation result.
- **M3 — proposed FiLM adapters.** Train the dialect-aware adapters and the new embedding. Code prepared; no real adaptation result.
- **M4 — larger reference.** Fine-tune upper model layers at 60 and 120 labelled minutes. Code prepared; no real adaptation result.

M2 is especially important: it asks whether any eventual M3 gain comes from dialect conditioning or merely from adding trainable capacity. A later, separate control study in [improvement.md](improvement.md) also proposes correct, shuffled, and absent dialect signals. Those controls, simpler baselines, and layer-placement tests are **not built or run yet** in the new notebook.

## 9. The planned labelled-minute and active-learning study

The primary experiment would reveal **0, 15, 30, 60, or 120 minutes** of a target dialect's *training-pool* transcripts. The 0-minute point is M0. For each nonzero budget, the code would fit M1–M3; M4 is limited to 60 and 120 minutes because it is expensive. The [protocol](configs/protocol.json) lists three seeds and early stopping on **held-out validation greedy WER**, with a maximum of 2,000 updates. Only after choosing a run should the held-out test be used for its reported WER/CER. A learning-curve plot would show WER against labelled minutes; it cannot honestly be drawn yet because the adaptation runs have not completed.

The second question is **which clips to label**. The plan compares random selection (**S0**) with high model uncertainty (**S1**), acoustic-feature diversity (**S2**), and a mixture (**S3**). An optional **S4** adds pitch or prosody features. [adapt/selection_scores.py](adapt/selection_scores.py) implements the scores and [adapt/run_active_learning.py](adapt/run_active_learning.py) implements the rounds. Since the corpus already has transcripts, a selected clip is treated as if an annotator had just labelled it. This is a simulation of annotation cost, not a real user study or proof of time saved by human annotators. The eventual report should show uncertainty intervals and compare each strategy with random selection at the same cumulative minutes.

## 10. Why the work stopped at this point

This is the part that needs to be said clearly. Training speech models on long recordings was demanding on the local machine, which has an approximately **8 GB GPU and 16 GB of system RAM**. An older data-loading path was measured at about **79 seconds per optimizer step**. The revised base-10 run was faster, averaging **12.2 seconds per step over its final 437 steps**; those are measurements from different portions of work, not a controlled speed benchmark. The base-10 model nevertheless finished. The project also observed that extra data-loader workers could be killed by memory pressure, and that GPU memory spilling into system RAM can make a run much slower. These practical constraints shaped the cache and adapter design. [HANDOUT.md](HANDOUT.md) and [README.md](README.md) record the measurements and cautions.

The feature cache then completed for **3,055 held-out clips**, using **5.21 GB** of disk space. Its reconstruction check passed on six clips: the shortcut path matched the full model, with identical top-scoring characters on all checked frames. The saved gate is at `D:\bangla_cache\features\reconstruction_gate.json` in this local setup. This confirms the prepared cache path for those checks; it does not validate a trained adapter.

The next stage was **shared adapter pretraining on the ten base dialects**. This stage is needed before M1/M3: the adapter's initial output projection is zero, so a new dialect embedding cannot learn usefully until the shared adapter has learned to respond. Unlike the later held-out feature-cache training, this pretraining stage still runs live audio through the frozen lower layers and repeatedly evaluates on a 380-clip validation subset. The notebook printed validation WER **0.6819 at update 0**, **0.6725 at update 200**, and **0.6734 at update 400**. The configured maximum was 4,000 updates, with early stopping possible. The notebook then records a **`KeyboardInterrupt`**. Given the resource and time burden, I stopped the run abruptly rather than completing this stage. I should present those three values only as a partial training trace, not as a finished adaptation result.

There is an important practical consequence: [adapt/pretrain_base10.py](adapt/pretrain_base10.py) writes `adapters.pt` only after its training loop exits normally. The interrupted run left **no saved shared adapter checkpoint** in `adapt/base10_sdfilm/`. The later notebook stages checked for that file and skipped the adapter sanity check, budget sweep, and active-learning runs. The current pretraining function also does not resume midway from update 400. Continuing this exact implementation would require rerunning that stage or adding safe intermediate checkpoints first.

```mermaid
flowchart LR
    A[All-12 baseline<br/>complete] --> B[Base-10 model and M0<br/>complete]
    B --> C[Feature cache and numerical gate<br/>complete]
    C --> D[Shared adapter pretraining<br/>interrupted at update 400]
    D -. needs saved adapter .-> E[Budget sweep<br/>not run]
    E -.-> F[Active learning and final curves<br/>not run]
```

*Figure 5. This is the actual progress boundary. The project has a valid zero-shot result and prepared downstream code, but it has not yet demonstrated how many labelled minutes improve a new dialect.*

## 11. Drawbacks and next defensible steps

The measured baseline is useful, but the thesis claim is presently narrower than the full improvement plan. The following limitations should be raised plainly with a supervisor:

1. **No completed unseen-dialect adaptation result.** The 0-minute M0 point is measured. The 15–120-minute curves and active-selection comparison are pending. I should not claim M1, M2, or M3 beats M0 yet.
2. **Compute and memory cost.** A frozen backbone and cached features reduce later work, but pretraining the shared adapter still requires repeated full lower-layer audio passes. The interrupted run also exposed the need for a restartable checkpoint during that stage.
3. **Proxy dialects, not a new field dataset.** Chittagong and Rangpur exist in RegSpeech12 and their transcripts are already present. The protocol withholds them from base-10 training and simulates later labelling. Generalization to a genuinely new community remains untested.
4. **Possible speaker or session leakage.** Transcript matching found no duplicates, but the dataset lacks IDs that would allow a proper speaker-independent split check. The reported WER may therefore be optimistic in a way the available metadata cannot resolve.
5. **Uneven test sizes.** Overall WER is dominated by larger regions. Small per-region differences need confidence intervals; strong claims about Comilla or Noakhali are especially risky.
6. **Oracle dialect identity.** M1 and M3 are planned with the correct target dialect supplied. Automatic dialect identification and its controls are a separate unfinished part of the plan.
7. **One historical artifact is missing locally.** The all-12 score is recorded in earlier documentation, but its original saved checkpoint/predictions were not present in this workspace during this guide's review. That is a reproducibility task, not a reason to silently replace the number.

The next sensible technical step is to make shared adapter pretraining **save periodic, resumable checkpoints**, then finish that stage and record its runtime and validation curve. After that, run the small pipeline sanity check, then one held-out dialect and one budget first, before the full multi-seed sweep. The full experimental conclusion should wait for the completed test results, confidence intervals, and comparisons with random clip selection. These steps are already laid out in [improvement.md](improvement.md), Parts B and F, and the runnable stage order is in [README.md](README.md).

## 12. A short way to explain this in a meeting

> I first built a Bangla regional speech recognizer on the 12-dialect RegSpeech12 corpus. Its recorded overall test WER was 0.6645, better than the published BRDialect comparison of 0.741, but the per-dialect analysis showed persistent errors, especially in Rangpur and Chittagong. I then changed the thesis question from overall accuracy to how cheaply an unseen dialect can be added. I trained a new model on only ten dialects and withheld Chittagong and Rangpur. That base-10 model finished; on the two withheld test sets, its zero-shot WER was 0.8215. I prepared a leakage-free language model, a checked feature cache, several adaptation methods, and an active-learning comparison. The shared adapter pretraining then became too costly in time and resources on my local machine, and I interrupted it at update 400, before it saved a reusable adapter. So I can present the baseline, the error analysis, the valid zero-shot starting point, and the tested cache, while treating the adaptation curves as the next experiment rather than a completed finding.

The two questions for supervision are whether the **data-efficiency study** remains the right central thesis target and what compute or experiment-scope adjustment would let the interrupted adapter stage and a small, statistically honest comparison finish.

---

**Figure provenance.** Figures 1 and 3 plot numbers already recorded in [improvement.md](improvement.md), [results.md](results.md), and the saved base-10 region report. They can be regenerated with [scripts/make_guide_figures.py](scripts/make_guide_figures.py). Figures 2, 4, and 5 are explanatory diagrams, with planned stages labelled as such.
