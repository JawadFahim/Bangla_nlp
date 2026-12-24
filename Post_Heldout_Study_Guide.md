# Bangla ASR Thesis: What Happens After Held-Out Dialect Training?

*A step-by-step study guide for the RegSpeech12 Bengali dialect ASR project*

**Source:** [improvement.md (v3.3)](https://github.com/JawadFahim/Bangla_nlp/blob/main/improvement.md) and the [repository README](https://github.com/JawadFahim/Bangla_nlp).

This guide explains what happens **after Base-10 held-out dialect training**, following the implementation phases in Part F of the improvement plan and connecting them to the research objectives in Part B. Rather than focusing on Python implementation, the emphasis is on understanding the reasoning behind the process.

> **Note:** The numerical examples, learning curves, selection scores, and control results in this guide are illustrative unless explicitly described as measured in the repository. They are not new thesis results. The original interactive illustrations have been converted into Markdown-compatible diagrams, static examples and tables.

## Contents

1. [Where are we after held-out dialect training?](#1-where-are-we-after-held-out-dialect-training)
2. [Evaluate Base-10 — the zero-shot experiment (M0)](#2-evaluate-base-10--the-zero-shot-experiment-m0)
3. [Caching the hidden states and logits](#3-caching-the-hidden-states-and-logits)
4. [Understanding adapters](#4-understanding-adapters)
5. [SD-FiLM adapters — the dialect-aware architecture](#5-sd-film-adapters--the-dialect-aware-architecture)
6. [Pre-training the shared SD-FiLM adapters](#6-pre-training-the-shared-sd-film-adapters)
7. [The adaptation methods — M0 to M4](#7-the-different-adaptation-methods--m0-to-m4)
8. [The budget sweep — how much data do we need?](#8-the-budget-sweep--how-much-data-do-we-need)
9. [Active learning — selecting which recordings to label](#9-active-learning--selecting-which-recordings-to-label)
10. [How the active-learning loop works](#10-how-the-active-learning-loop-actually-works)
11. [Calculating annotation savings](#11-calculating-annotation-savings)
12. [Error analysis — substitutions, deletions and insertions](#12-error-analysis--substitutions-deletions-and-insertions)
13. [The real-world inference system](#13-the-real-world-inference-system)
14. [Phase 6 — Proving that SD-FiLM actually works](#14-phase-6--proving-that-sd-film-actually-works)
15. [Connecting the entire thesis together](#15-connecting-the-entire-thesis-together)

---

# 1. Where are we after held-out dialect training?

At this point, you have deliberately excluded two dialects from your ASR model's training:

- Chittagong
- Rangpur

Your IndicWav2Vec model is fine-tuned on the remaining ten dialects. We call this model **Base-10**.

```mermaid
flowchart TD
    A["10 known dialects<br/>Audio + transcripts"] --> C["Base-10 ASR model"]
    B["2 unseen dialects<br/>Chittagong and Rangpur"] -. "Excluded from initial training" .-> C
    C --> D["Research question: How can we teach this model<br/>the unfamiliar dialects using as little labelled audio as possible?"]
    classDef base fill:#e5f0ff,stroke:#235ab0,color:#163660
    classDef target fill:#fff0dc,stroke:#d78d27,color:#75450b
    class A,C base
    class B target
```

Imagine a person who understands ten regional varieties of Bengali but has never encountered Chittagonian.

They already understand Bengali grammar, many words and general speech patterns. You wouldn't teach them Bengali from the beginning again. Instead, you would teach them the particular pronunciation and linguistic patterns they are unfamiliar with.

That is essentially what you are trying to achieve with your model through **dialect adaptation**.

Your thesis now investigates three things:

1. **How much data is needed?** Is 15 minutes of labelled Chittagonian speech enough? Or do we need two hours?
2. **How should the model learn?** Which adaptation method works best with limited data?
3. **Which recordings should we label?** Can we carefully select informative audio instead of randomly labelling recordings?

These three questions drive almost everything that follows.

---

# 2. Evaluate Base-10 — the zero-shot experiment (M0)

*IMPL-P1.5*

Before teaching the model anything about Chittagong or Rangpur, you need to see how well it performs on them naturally.

This is known as **zero-shot evaluation**.

Zero-shot means the model receives zero labelled examples from the target dialect for adaptation.

```mermaid
flowchart TD
    A["Unseen Chittagong audio"] --> B["Base-10 model<br/>No Chittagong adaptation"]
    B --> C["Predicted Bengali transcript"]
    C --> D["Compare against actual transcript<br/>Calculate WER and CER"]
    classDef base fill:#e5f0ff,stroke:#235ab0,color:#163660
    class B base
```

You call this experiment **M0**.

Suppose the zero-shot model produces a WER of 90% for Chittagong. After adapting it with 30 minutes of data, suppose WER becomes 80%.

You can now say the adaptation reduced WER by 10 percentage points.

Without M0, you wouldn't know how much your adaptation actually helped.

You also have another useful reference: your original all-12 model, which was trained with both dialects included.

| Reference | Meaning |
|---|---|
| M0 — Base-10 | Performance without target-dialect adaptation data |
| Adapted Base-10 | Performance with a limited amount of target-dialect data |
| All-12 model | Full-data reference for comparison |

The goal is to see how close the adapted Base-10 can get to the full-data model using only a fraction of the labelled data. The all-12 model is a useful benchmark, not a guaranteed mathematical performance ceiling.

---

# 3. Caching the hidden states and logits

*IMPL-P2.1 — Cache frozen Base-10 features*

This section may initially seem unnecessarily complicated, but its purpose is simply to **make the remaining experiments much faster**.

## 3.1 Understanding the model's internal structure

Your wav2vec2 model has 24 Transformer encoder layers, numbered from 0 to 23.

When an audio file enters the model, it doesn't immediately turn into text. It passes through multiple stages of processing.

```mermaid
flowchart TD
    A["Raw speech waveform"] --> B["Feature extractor<br/>Converts waveform into numerical representations"]
    B --> C["Transformer layers 0–15<br/>First 16 layers of speech processing"]
    C --> D["Hidden state h16<br/>Save this intermediate representation on disk"]
    D --> E["Transformer layers 16–23<br/>Where dialect adaptation will take place"]
    E --> F["Final layer normalization + CTC head → logits"]
    F --> G["Decoder → final transcript"]
    classDef frozen fill:#e5f0ff,stroke:#235ab0,color:#163660
    classDef cache fill:#fff0dc,stroke:#d78d27,color:#75450b
    classDef adapt fill:#e0f2e5,stroke:#25764b,color:#164e32
    class B,C frozen
    class D cache
    class E adapt
```

Each layer takes numerical information from the previous layer, processes it and passes the result to the next layer.

The intermediate numerical representation is called a **hidden state**.

Generally, earlier layers learn more basic acoustic properties, while later layers learn more task-specific and contextual representations of speech.

Your thesis proposes placing dialect adapters in the last eight layers.

## 3.2 What exactly is freezing?

Freezing a model means its existing weights are not allowed to change during training.

Imagine that your model contains approximately 315 million parameters. Normally, fine-tuning involves updating a large number of these parameters.

However, in your approach, you want to preserve the knowledge that Base-10 has already acquired.

Therefore:

- Base-10's original weights remain frozen in M1–M3.
- Small additional trainable components are introduced.
- Only those new components are updated.

This is called **Parameter-Efficient Fine-Tuning (PEFT)**.

## 3.3 Why do we cache h16?

Since the lower sixteen Transformer layers are frozen, they will produce the same representations for the same audio when run deterministically.

Imagine running 84 adaptation experiments, each repeatedly processing audio through those same frozen layers.

That would waste a significant amount of computation.

Instead, you process each clip once and store the intermediate output directly before layer 16.

```mermaid
flowchart TD
    subgraph W["Without caching — repeated for every training run"]
        A["Raw audio"] --> B["Feature extractor + layers 0–15"]
        B --> C["Layers 16–23 + adapters"]
    end
    subgraph X["With caching — skip repeated lower-layer computation"]
        D["Saved h16.npy"] --> E["Layers 16–23 + adapters"]
    end
    classDef costly fill:#fbe6e6,stroke:#b95a5a,color:#6e2424
    classDef learn fill:#e0f2e5,stroke:#25764b,color:#164e32
    class B costly
    class C,E learn
```

You are essentially saying:

> I have already processed the first sixteen layers. Why should I calculate the same thing again?

The document estimates roughly 40 minutes to cache the 3,055 held-out train, validation and test clips.

Later experiments still need to execute the upper layers, so caching doesn't eliminate all computation, but it substantially reduces it.

## 3.4 What are the different cached files?

| File | What it contains | What it's used for |
|---|---|---|
| `h16.npy` | Intermediate speech features before layer 16 | Adapter training |
| `logits.npy` | Raw output scores of the CTC head | Decoding and uncertainty calculation |
| `pooled_l12.npy` | Summarized layer-12 speech features | Dialect classification |
| `pooled_l16.npy` | Summarized layer-16 speech features | Dialect classification and diversity sampling |

### What is a logit?

Suppose the model is processing a small portion of speech and has to decide which Bengali character is being spoken.

It might produce raw scores such as:

| Character | Logit |
|---|---:|
| ক | 3.0 |
| খ | 1.0 |
| গ | 0.5 |

These scores aren't probabilities yet. After applying a function called **softmax**, they become probabilities that sum to one.

We will use these probabilities later to understand how confident or confused the model is.

### What is a pooled hidden state?

An audio recording has many time frames. If each frame is represented by 1,024 numbers, a full recording might contain hundreds of rows of those numbers.

Mean pooling averages the valid time frames and produces a single 1,024-dimensional vector representing the entire recording.

Instead of having thousands of numbers arranged over time, you obtain one compact representation of the recording's overall characteristics.

This becomes particularly important in active learning.

## 3.5 The hard gate

Before proceeding, your code verifies that using the cached hidden states produces effectively the same results as running the entire original model.

If the two paths disagree substantially, the cache cannot be trusted.

The check protects you from conducting days of experiments using incorrect intermediate representations.

---

# 4. Understanding adapters

Before going into the different adaptation methods, you need to understand what an adapter actually is.

An **adapter** is a small neural network inserted into or attached to an existing large neural network.

Instead of changing millions of original model weights, we allow this small network to learn corrections.

Your project uses a **bottleneck adapter**.

```mermaid
flowchart TD
    H["Original hidden state<br/>1,024 dimensions"] --> D["Down-projection<br/>Compress to 64 dimensions"]
    D --> G["GELU activation"]
    G --> U["Up-projection<br/>Expand back to 1,024 dimensions"]
    U --> A["Add learned correction to original hidden state"]
    H --> A
    A --> O["Modified hidden state"]
    classDef adapt fill:#e0f2e5,stroke:#25764b,color:#164e32
    class D,G,U adapt
```

The original hidden state contains 1,024 features.

The adapter:

1. Compresses those features into 64 dimensions.
2. Processes them using an activation function called GELU.
3. Expands them back to 1,024 dimensions.
4. Adds the result to the original hidden state.

Mathematically:

$$
h'=h+\operatorname{Up}(\operatorname{GELU}(\operatorname{Down}(h)))
$$

Here:

- $h$ is the original hidden state.
- $h'$ is the modified hidden state.
- Down reduces the dimensions.
- Up restores the dimensions.

Notice that the original information $h$ isn't discarded.

The adapter learns a **correction** to the knowledge already contained in Base-10.

Imagine Base-10 has learned to recognize a word pronounced in a particular way. The adapter helps adjust its internal processing when the same word is pronounced differently in another dialect.

Since the adapter's up-projection starts with zero weights, the initial correction is zero. At the beginning, it doesn't disturb the original model's behaviour.

---

# 5. SD-FiLM adapters — the dialect-aware architecture

SD-FiLM stands for **Soft-Dialect Feature-wise Linear Modulation**.

A normal adapter learns a general correction.

A dialect-conditioned adapter learns a correction that can change depending on the dialect being spoken.

That is the key difference.

## 5.1 Dialect embeddings

Your project represents each dialect using a vector of 32 trainable numbers.

For example, consider these simplified, imaginary embeddings:

| Dialect | Embedding |
|---|---|
| Sylhet | [0.2, 0.8, −0.1, ...] |
| Barishal | [0.7, −0.3, 0.5, ...] |
| Sandwip | [0.1, 0.6, 0.3, ...] |

These numbers aren't manually selected. They are learned during training.

The vector provides a compact representation that the model can use to customize its acoustic processing for a dialect.

Think of the embedding as a **dialect profile**.

## 5.2 How does FiLM use the embedding?

FiLM generates two sets of values from that dialect profile:

- **Gamma (γ):** Controls how strongly certain features are emphasized or suppressed.
- **Beta (β):** Shifts the values of certain features.

The adapter's 64-dimensional representation is modified using:

$$
a' = a \odot (1+\gamma)+\beta
$$

Suppose one feature inside the adapter has value 2.

| Original feature | Gamma | Beta | Calculation | Modified feature |
|---:|---:|---:|---|---:|
| 2 | 0 | 0 | 2(1 + 0) + 0 | 2 |
| 2 | 0.5 | 1 | 2(1 + 0.5) + 1 | 4 |
| 2 | −0.5 | 0 | 2(1 − 0.5) + 0 | 1 |
| 2 | 0 | −1 | 2(1 + 0) − 1 | 1 |

If gamma and beta are both zero, the feature remains unchanged.

But for different dialects, the learned embeddings generate different gamma and beta values. This allows the acoustic processing to behave differently depending on the dialect.

The complete SD-FiLM adapter at layer $k$ can be written as:

$$
h'=h+\operatorname{Up}_k\Big(\operatorname{GELU}(\operatorname{Down}_k(h))\odot(1+\gamma_k(z))+\beta_k(z)\Big)
$$

The dialect embedding $z$ determines the scale and shift applied inside that particular adapter.

## 5.3 Why is it called *soft* dialect conditioning?

Suppose a dialect classifier analyzes a recording and finds these illustrative probabilities:

| Dialect | Probability |
|---|---:|
| Sandwip | 55% |
| Noakhali | 30% |
| Barishal | 15% |

Instead of simply deciding that the dialect is Sandwip, the SD-FiLM design allows the model to combine the three dialect embeddings according to these probabilities.

$$
z=0.55E_{\text{Sandwip}}+0.30E_{\text{Noakhali}}+0.15E_{\text{Barishal}}
$$

This gives the model a blended dialect profile instead of forcing it to choose a single one.

However, there is an important distinction in your current held-out experiment: **M1 and M3 are explicitly told which new dialect they are adapting to.** They use oracle conditioning rather than relying on automatic dialect classification, because the ten-class classifier cannot recognize a newly introduced eleventh class without being extended.

---

# 6. Pre-training the shared SD-FiLM adapters

*IMPL-P2.2*

At this stage, you attach eight SD-FiLM adapters to Base-10, one to each of layers 16–23.

But don't introduce Chittagong or Rangpur yet.

You first train these adapters using the same ten dialects that were used for Base-10.

```mermaid
flowchart TD
    A["Labelled speech from 10 base dialects"] --> B["Frozen Base-10<br/>Weights unchanged"]
    B --> C["SD-FiLM adapters<br/>Train weights and dialect embeddings"]
    C --> D["Predicted transcript"]
    D --> E["Compare with actual transcript<br/>Update adapters"]
    classDef base fill:#e5f0ff,stroke:#235ab0,color:#163660
    classDef learn fill:#e0f2e5,stroke:#25764b,color:#164e32
    class B base
    class C,E learn
```

### Why do this extra training?

You want the adapters to learn **how to adapt the model to different dialects in general** before you ask them to handle a new one.

Imagine training a teacher to teach students with ten different accents. Once that teacher develops experience adapting to different accents, it becomes easier to handle an eleventh.

After this stage, you save:

- The trained shared adapter weights.
- The ten learned dialect embeddings.
- The metadata identifying which embedding belongs to which dialect.

These pretrained adapters become the starting point for M1 and M3.

Your document explicitly states that this stage is necessary. Without pretraining, the zero-initialized up-projections prevent an embedding-only method from learning useful corrections.

---

# 7. The different adaptation methods — M0 to M4

*IMPL-P3.1*

Now comes one of the most important parts of your thesis.

You have to determine **what is the best way to teach Base-10 a new dialect with limited labelled data?**

You try several methods rather than assuming that SD-FiLM will automatically be the best.

## M0 — No adaptation

This is the zero-shot model discussed earlier.

- No additional training.
- No new dialect embeddings.
- No adapters trained on the target dialect.
- Zero trainable parameters.

It tells you how well the model performs without any help.

## M1 — Train only a dialect embedding

You take the previously trained SD-FiLM adapters, which already understand ten dialects.

Then you add a new row to the embedding table for Chittagong.

| Embedding table row | Number of values | Status |
|---|---:|---|
| Base dialect 1 | 32 | Frozen |
| Base dialect 2 | 32 | Frozen |
| Base dialect 3 | 32 | Frozen |
| ... | ... | Frozen |
| Base dialect 10 | 32 | Frozen |
| **Chittagong** | **32** | **Trainable** |

Everything else remains frozen:

- Base-10 weights are frozen.
- Pretrained adapter weights are frozen.
- Existing dialect embeddings are frozen.
- Only the 32 numbers representing Chittagong are updated.

**Total trainable parameters: 32.**

This is extremely parameter-efficient.

The research question is whether the adapters have already learned sufficiently general dialect adaptation behaviour that simply introducing a new dialect embedding is enough.

The disadvantage is that 32 parameters may not provide enough flexibility for a very distinct dialect.

## M2 — Plain bottleneck adapters

In this method, you introduce fresh bottleneck adapters without using dialect conditioning.

You don't load the pretrained SD-FiLM adapters from Phase 2.

You train the new adapters using only the limited labelled speech from Chittagong or Rangpur.

The FiLM component is disabled.

**Total trainable parameters: 1,057,280.**

This method serves as an important comparison against M3.

It helps determine whether simply adding trainable capacity can improve dialect recognition, even without providing the model with explicit dialect information.

## M3 — Full SD-FiLM adaptation

Here, you combine M1 and M2's basic ideas.

You load the previously trained SD-FiLM adapters, add a new dialect embedding, and allow both the adapter network and dialect embedding parameters to be optimized using the limited target-dialect data.

**Total trainable parameters: 1,091,424.**

This is your proposed dialect-aware adaptation method.

Unlike M1, the adapters themselves can change to accommodate previously unfamiliar speech patterns.

Unlike M2, the model starts with pretrained dialect-aware adapters and receives explicit dialect information.

It is expected to be more flexible than M1 while being relatively economical compared to fine-tuning large portions of Base-10. Whether it actually performs better must be established through the experiments.

## M4 — Fine-tuning upper Transformer layers

This is a more conventional method.

Rather than inserting small adapters, you allow a selected number of Base-10's upper Transformer layers to update their original parameters.

It potentially provides much more learning capacity, but also requires:

- More GPU memory.
- More computation.
- Greater care when training on small datasets.

Because it is expensive, your plan only tests M4 at 60 and 120 minutes.

## Comparing all five methods

| Method | Lower layers | Upper layers | Adapters | Dialect embeddings | Trainable adaptation parameters |
|---|---|---|---|---|---:|
| M0 — Zero-shot | Frozen | Frozen | Not used | Not used | 0 |
| M1 — Embedding only | Frozen | Frozen | Frozen | New row trainable | 32 |
| M2 — Plain adapters | Frozen | Frozen | Trainable | Not used | 1,057,280 |
| M3 — SD-FiLM | Frozen | Frozen | Trainable | Trainable | 1,091,424 |
| M4 — Upper-layer fine-tune | Frozen | Selected layers trainable | Not used | Not used | Depends on unfrozen layers |

An important detail: since M2 uses fresh adapters and M3 uses pretrained ones, their performance difference alone cannot establish that dialect conditioning is solely responsible for an improvement. The controlled comparisons later in Phase 6 address this issue.

---

# 8. The budget sweep — how much data do we need?

*IMPL-P3.2*

Now that you have defined your adaptation methods, it's time to test them.

You don't immediately give them all the available labelled Chittagong audio. That would defeat the purpose of your research.

Instead, you define four annotation budgets:

- 15 minutes
- 30 minutes
- 60 minutes
- 120 minutes

Here, **minutes refer to the total duration of audio for which transcripts are made available for adaptation. They do not mean training time.**

For example, the 15-minute budget might contain 50 or 60 short recordings, depending on their lengths.

## 8.1 How the held-out data is divided

Your document records 2,443 held-out training clips across Chittagong and Rangpur, representing approximately 11.41 hours of audio.

| Data split | Number of clips | Purpose |
|---|---:|---|
| Training pool | 2,443 | Select limited amounts of audio from here for adaptation |
| Validation | 306 | Decide when training should stop and choose hyperparameters |
| Test | 306 | Reserved for measuring final performance |

The test data must never be used to train the adapters or choose training settings.

Also, the labelled validation data is separate from the adaptation budget. In your thesis, be transparent about that distinction: 15 minutes of adaptation data does not mean only 15 minutes of labelled target-dialect data was used anywhere in the research protocol.

## 8.2 How one experiment works

Let's say you are running M3 for Chittagong at a 15-minute budget.

You will:

1. Randomly select 15 minutes of recordings from the Chittagong training pool.
2. Retrieve the correct transcripts of those recordings.
3. Load their cached `h16` features.
4. Load the pretrained SD-FiLM adapters.
5. Add the Chittagong dialect embedding.
6. Train the adapter system using CTC loss.
7. Select the best checkpoint based on validation WER.
8. Evaluate the trained model on the separate Chittagong test set.

Then you repeat this process for 30, 60 and 120 minutes.

The same procedure is used for Rangpur and the other adaptation methods.

## 8.3 Why use three seeds?

Imagine that you randomly select 15 minutes of Chittagong recordings. By chance, you might select unusually clear and informative speech.

Someone else might randomly select 15 minutes of noisy or repetitive speech.

These two selections could produce very different WER values.

Therefore, you conduct each experiment three times using different random seeds. This reduces dependence on one lucky or unlucky selection.

For a fair comparison between adaptation methods, matching seeds should also correspond to matching training subsets.

## 8.4 How many experiments are there?

For M1, M2 and M3:

$$
3\times2\times4\times3=72
$$

- 3 adaptation methods.
- 2 dialects.
- 4 data budgets.
- 3 seeds.

For M4:

$$
1\times2\times2\times3=12
$$

Therefore, the budget sweep contains **84 adaptation runs**, excluding the zero-shot evaluation and additional experiments.

This is exactly why the caching system introduced earlier is so important.

## 8.5 What will the results look like?

The following table contains the **hypothetical WER values (%)** from the example learning curves, not actual experimental results.

| Labelled minutes | M1 | M2 | M3 | M0 zero-shot reference | All-12 reference |
|---:|---:|---:|---:|---:|---:|
| 0 | — | — | — | 92 | 79.6 |
| 15 | 89 | 88 | 85 | 92 | 79.6 |
| 30 | 87 | 85 | 82 | 92 | 79.6 |
| 60 | 86 | 82 | 80 | 92 | 79.6 |
| 120 | 85 | 80 | 78 | 92 | 79.6 |

When plotted, the horizontal axis represents how much labelled audio you provide.

The vertical axis represents WER (Word Error Rate). Lower is better.

If M3's curve decreases much faster than M2's, it would suggest that M3 is a more data-efficient adaptation method.

If M1 performs almost as well as M3, that would be particularly interesting because M1 only trains 32 parameters.

These learning curves answer your first two research questions.

---

# 9. Active learning — selecting which recordings to label

*IMPL-P4.1 and P4.2*

This is where your thesis goes beyond conventional fine-tuning.

Until now, you have been randomly selecting recordings for adaptation.

But is random selection the smartest use of a limited annotation budget?

Suppose someone provides you with 500 unlabelled Chittagonian recordings and tells you that you can only afford to annotate 15 minutes.

Some recordings might contain speech patterns that the model already recognizes well. Others might contain unfamiliar pronunciations that could teach the model something genuinely new.

**Active learning attempts to choose the most useful recordings to annotate.**

Rather than asking a human to label everything, the model helps decide where human annotation is most valuable.

Your project compares five selection strategies.

## S0 — Random selection

Select recordings uniformly at random until the available minutes are filled.

This is the reference strategy. If a more complicated strategy cannot outperform random selection, its additional complexity might not be worthwhile.

## S1 — Uncertainty sampling

Choose the recordings that the model is most confused about.

But how does the computer know that it is confused?

It uses **entropy**.

### Understanding entropy

Imagine the model is predicting a Bengali character.

Consider the following examples:

| Character | Confident prediction | Confused prediction |
|---|---:|---:|
| ক | 95% | 35% |
| খ | 3% | 33% |
| গ | 2% | 32% |
| **Entropy** | **Low** | **High** |

In the first case, the model strongly believes the correct character is ক.

In the second, it struggles to decide between all three characters.

Entropy measures this uncertainty mathematically:

$$
H=-\sum_i p_i\log(p_i)
$$

The more evenly distributed the probabilities are, the higher the entropy.

Your recordings contain many time frames, and each frame produces its own CTC output probabilities. You calculate entropy for each valid frame and then take the mean across the recording.

$$
H_{\text{clip}}=\frac{1}{T}\sum_{t=1}^{T}H_t
$$

Clips with high mean entropy are prioritized for annotation.

The idea is to teach the model things that it currently finds difficult.

However, high entropy can also be caused by noise or poor recording quality. It doesn't always indicate useful dialect information.

## S2 — Diversity sampling

This strategy addresses a different problem.

Imagine that all ten of your most uncertain clips happen to be from the same speaker, saying very similar things.

Annotating all ten might be wasteful because they contain repetitive information.

Diversity sampling instead attempts to select recordings representing different acoustic patterns.

Your project uses **K-means clustering** on the previously saved pooled hidden states.

```text
  Cluster A                     Cluster B
      · ·                          · ·
    · ★ · ·                      · ★ ·
      ·                            ·


  Cluster C                     Cluster D
     · · ·                        · · ·
    · ★ ·                        · ★ ·
       ·                           ·

  · = recording     ★ = selected recording
```

Each dot represents a speech recording. Similar feature vectors form clusters. The selected points represent recordings chosen from different clusters.

This is a simplified 2D illustration; the actual feature vectors are 1,024-dimensional.

K-means divides the recordings into groups according to similarities in their numerical representations. Your document proposes eight clusters.

You then sample across the different clusters to obtain a varied set of recordings.

This helps avoid spending the whole annotation budget on one kind of speech.

Keep in mind that the clusters might also reflect speaker characteristics or recording conditions, not purely linguistic dialect characteristics.

## S3 — Hybrid: uncertainty + diversity

This combines the previous two strategies.

We want clips that are:

- Difficult for the model.
- Different from each other.

Suppose we have three clusters with several candidate recordings.

| Cluster A | Cluster B | Cluster C |
|---|---|---|
| A1: 0.95 | B1: 0.90 | C1: 0.85 |
| A2: 0.92 | B2: 0.75 | C2: 0.70 |
| A3: 0.89 | B3: 0.60 | C3: 0.65 |

The numbers represent hypothetical entropy scores.

If we simply select the top three highest-entropy clips, we get A1, A2 and B1.

But this ignores Cluster C completely.

Your hybrid strategy uses a **round-robin** method:

1. Select A1 — the most uncertain recording in A.
2. Select B1 — the most uncertain recording in B.
3. Select C1 — the most uncertain recording in C.
4. Return to A and select A2.
5. Continue until the annotation budget is filled.

This balances information value and variety.

## S4 — Hybrid + prosody (optional)

Prosody refers to aspects of speech such as pitch, intonation, stress and rhythm.

Two people may say the same word but speak with different pitch patterns.

S4 introduces additional pitch-related features into the diversity calculation.

Your code uses four F0 statistics:

| Feature | Meaning |
|---|---|
| Mean F0 | Average fundamental frequency, related to average pitch |
| F0 range | How much pitch varies |
| F0 slope | Whether pitch generally rises or falls |
| Voiced ratio | Proportion of frames containing voiced speech |

These features are appended to the acoustic feature representation before clustering.

The hypothesis is that pitch-related characteristics may help select more varied dialect recordings. Your document treats this as optional, and the specific linguistic motivation regarding Chittagonian pitch patterns still needs literature verification.

---

# 10. How the active-learning loop actually works

Understanding the selection strategies individually is not enough. You also need to understand how they work together with model training.

Suppose you are performing active learning for Chittagong using S3 and SD-FiLM (M3).

```mermaid
flowchart TD
    A["Unlabelled Chittagong training pool"] --> B["Score recordings<br/>Calculate uncertainty and diversity"]
    B --> C["Select the most informative clips"]
    C --> D["Reveal their correct transcripts"]
    D --> E["Train M3 using all selected, labelled recordings"]
    E --> F["Evaluate WER and re-score remaining unlabelled clips"]
    F --> G{"Next annotation round?"}
    G -->|Yes| B
    G -->|No| H["Compare final learning curves"]
    classDef score fill:#e5f0ff,stroke:#235ab0,color:#163660
    classDef labels fill:#fff0dc,stroke:#d78d27,color:#75450b
    classDef learn fill:#e0f2e5,stroke:#25764b,color:#164e32
    class B score
    class D labels
    class E learn
```

## Round 1 — 15 minutes

You start with zero labelled target-dialect training recordings.

1. Base-10 produces predictions for the unlabelled recordings.
2. The selection strategy chooses 15 minutes of informative recordings.
3. You reveal their correct transcripts.
4. You adapt M3 using those transcripts.
5. You measure performance.

## Round 2 — 30 minutes

Now the model has already learned from the initial 15 minutes.

Consequently, the recordings it finds difficult may have changed.

You use the currently adapted model to recalculate uncertainty on the remaining pool, select another 15 minutes and add it to the existing labelled set.

The total becomes 30 minutes.

The adaptation is then retrained from its original pretrained starting point using all 30 minutes. This makes comparisons between data budgets more consistent.

## Round 3 and Round 4

The process continues.

| Round | New audio selected | Cumulative labelled audio |
|---|---:|---:|
| 1 | 15 minutes | 15 minutes |
| 2 | 15 minutes | 30 minutes |
| 3 | 30 minutes | 60 minutes |
| 4 | 60 minutes | 120 minutes |

### Are we actually asking humans to label recordings?

No. Your experiment is a **simulated-oracle active-learning study**.

Since RegSpeech12 already contains correct transcripts, you pretend that the training pool is initially unlabelled.

When the algorithm selects a recording, you reveal its existing transcript.

This simulates a real-world situation where a human would have to listen to the recording and write down what was spoken.

It allows you to investigate annotation efficiency without actually hiring annotators.

---

# 11. Calculating annotation savings

*IMPL-P4.3*

The ultimate goal of active learning is not simply to reduce WER. It is to achieve a particular level of performance with less annotation effort.

Consider a hypothetical experiment with a target WER of 80%:

| Strategy | Minutes of labelled audio needed to reach 80% WER |
|---|---:|
| Random selection (S0) | 120 |
| Hybrid selection (S3) | 60 |

If random selection requires 120 minutes to reach a particular WER, but hybrid selection only requires 60 minutes, then:

$$
\text{Savings}=\frac{120-60}{120}\times100=50\%
$$

This would be a meaningful practical contribution.

Someone creating an ASR system for a previously unsupported Bengali dialect could potentially reduce the amount of audio they need to annotate.

Your study uses the midpoint between M0's WER and the all-12 model's WER as a possible target.

For example:

- Zero-shot WER = 90%.
- All-12 reference WER = 70%.

$$
\text{Target WER}=\frac{90+70}{2}=80\%
$$

If a selection strategy never reaches this target within 120 minutes, you report that it did not reach the target. You don't guess its performance beyond the measured budgets.

---

# 12. Error analysis — substitutions, deletions and insertions

*IMPL-P5.1*

Just measuring WER will tell you whether the model improved, but it won't necessarily tell you **why**.

Remember the WER formula:

$$
WER=\frac{S+D+I}{N}\times100\%
$$

Where:

- **S:** Substitutions — incorrect words.
- **D:** Deletions — missing words.
- **I:** Insertions — unnecessary extra words.
- **N:** Total reference words.

Consider the following simple example:

| | Transcript |
|---|---|
| Correct transcription | আমি আজ বাজারে যাব |
| Model prediction | আমি **কাল** বাজারে যাব **না** |

- Substitution: আজ → কাল
- Insertion: না
- Deletions: None

$$
WER=\frac{1+0+1}{4}\times100\%=50\%
$$

Your existing all-12 model's analysis already identified different problems for different dialects.

For instance, Chittagong has a particularly high substitution rate.

After adaptation, you can investigate whether those substitutions have decreased. This provides stronger evidence about whether the adaptation is actually helping the model recognize unfamiliar pronunciation patterns.

You also report confidence intervals using bootstrap resampling. In simple terms, this helps you understand how reliable an observed improvement is, given that your test set contains a limited number of recordings.

---

# 13. The real-world inference system

*IMPL-P5.2*

Your research also includes a practical output: an improved speech transcription notebook called `bangla_asr_film_inference.ipynb`.

It introduces two particularly useful features.

## 13.1 Long audio chunking

Your ASR model was trained mainly on relatively short recordings.

If you provide a ten-minute continuous recording, it may require too much memory or perform poorly because the audio length differs substantially from its training examples.

The solution is to divide the recording into overlapping windows of up to 20 seconds.

```text
Continuous audio:  |----------------------------------------|

Window 1:          |------------|
Window 2:                    |------------|
Window 3:                              |------------|
Window 4:                                        |---------|
                              ^          ^
                         Windows overlap at boundaries
```

The windows overlap so that a word spoken at a boundary is not accidentally cut in half.

Your implemented notebook combines the resulting logits into a continuous sequence and decodes that sequence once, rather than trying to join several independently generated text transcripts.

## 13.2 Human-in-the-loop confidence flagging

Remember entropy from strategy S1?

You can reuse that same uncertainty signal in actual transcription.

If a part of the recording has high entropy, the model can flag it for human review.

**Illustrative transcription review output:**

| Segment | Transcription | Entropy | Status |
|---|---|---:|---|
| 00:00–00:18 | আজকে আমরা বাজারে যাব। | 0.24 | Low uncertainty |
| 00:18–00:36 | তারপর ওখান থেকে মাছ কিনব। | 0.39 | Low uncertainty |
| 00:36–00:54 | বিকালে আবার বাড়ির দিকে... | 0.83 | Needs review |

Instead of reviewing the complete transcription manually, a human can focus on the parts that are most likely to require correction.

Your current threshold of 0.55 is an initial setting, not a reliably calibrated error threshold. Further evaluation is needed before treating it as a dependable confidence measure.

---

# 14. Phase 6 — Proving that SD-FiLM actually works

This is an important scientific part of your thesis, although it is secondary to the main data-efficiency investigation.

Suppose you find that M3 improves WER.

A reviewer could ask:

> Did dialect conditioning improve the model, or did adding another million trainable parameters and pretraining simply give it more capacity?

You need controlled experiments to separate these explanations.

## 14.1 SD-FiLM controls

*IMPL-P6.1*

| Control | What happens | What it investigates |
|---|---|---|
| C0 | Original baseline without adapters | Reference performance |
| C1 | Adapters without dialect information | Benefit of extra adapter capacity |
| M | Adapters with predicted dialect probabilities | Benefit of automatic dialect conditioning |
| U | Adapters with the correct dialect supplied | Potential benefit with perfect dialect information |
| X | Adapters with incorrect or shuffled dialect information | Whether the model genuinely uses dialect information |

For example, suppose you have the following **hypothetical** results:

| Control | Illustrative WER |
|---|---:|
| C0 | 80% |
| C1 | 76% |
| M | 71% |
| U | 68% |
| X | 79% |

This would provide evidence that:

- C1 improves upon C0, meaning extra adapter capacity is helpful.
- M improves upon C1, suggesting dialect conditioning provides additional value when the comparison is properly controlled.
- U performs even better, suggesting better dialect classification could help.
- X performs worse than accurate conditioning, suggesting that correct dialect information matters.

These are hypothetical interpretations, not conclusions from your current experiments.

## 14.2 Simpler alternatives

*IMPL-P6.2*

A reviewer might also ask whether SD-FiLM is unnecessarily complicated.

You test two simpler alternatives:

- **B1:** Add one learned dialect-specific bias vector to the final hidden state.
- **B2:** Use FiLM shifting (beta) without FiLM scaling (gamma).

If these simpler alternatives perform just as well, then the more complicated full SD-FiLM architecture may not be necessary.

## 14.3 Layer-placement ablation

You also need to investigate why the adapters are placed in the last eight layers.

Why not layers 8–15? Why not alternate layers?

```text
Layer:        00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23
Middle:       ·  ·  ·  ·  ·  ·  ·  ·  A  A  A  A  A  A  A  A  ·  ·  ·  ·  ·  ·  ·  ·
Final:        ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  ·  A  A  A  A  A  A  A  A
Alternating:  ·  ·  ·  ·  ·  ·  ·  ·  A  ·  A  ·  A  ·  A  ·  A  ·  A  ·  A  ·  A  ·

A = adapter attached to layer; · = no adapter
```

An **ablation study** means changing one part of the architecture while keeping the other conditions consistent, so that you can isolate the effect of that design decision.

Here, you keep the adapter architecture fixed and change only the placement.

One technical detail: the cache at layer 16 cannot be used to train adapters starting at layer 8. You would need an earlier hidden-state cache or additional forward passes.

---

# 15. Connecting the entire thesis together

Here is the complete process after held-out training.

![Technical workflow for the held-out dialect study: define the base-10 and held-out splits, train the base model and measure the zero-shot floor, cache features once, fork into interrupted adapter pretraining and unblocked selection-score computation, show both the budget sweep and the active-learning loop blocked on that pretraining step, then validate, test, and report. Completed, interrupted, and still-to-run or still-to-build steps are marked.](reports/guide_figures/heldout_phase_flow.svg)

*Figure. The full held-out adaptation workflow, from the base-10/held-out split through the feature cache's fork into adapter pretraining and selection scoring, the two steps both still blocked on that pretraining, and on to validation, testing and reporting. Teal marks completed, measured work; amber marks the one interrupted step; purple marks code that runs but has not produced a real result yet, or that is not built at all. [Open the image at full size](reports/guide_figures/heldout_phase_flow.svg). Generated by [scripts/make_heldout_flow_diagram.py](scripts/make_heldout_flow_diagram.py).*

The simplified version below keeps only the broad stages; the figure above is the accurate, status-annotated one described in Part B/F of `improvement.md`.

```mermaid
flowchart TD
    A["Base-10 trained<br/>Chittagong and Rangpur remain held out"]
    A --> B["M0: Zero-shot evaluation<br/>Establish initial WER"]
    B --> C["Cache hidden states and logits<br/>Avoid repetitive computation"]
    C --> D["Pretrain shared SD-FiLM adapters<br/>Learn dialect-aware corrections using known dialects"]
    D --> E["Experiment 1: Budget sweep<br/>Compare M0–M4 at different annotation budgets<br/>How much data? Which method?"]
    E --> F["Experiment 2: Active learning<br/>Compare S0–S4 selection strategies<br/>Can we reduce annotation cost?"]
    F --> G["Analysis and validation<br/>WER, CER, error types, savings and ablations"]
    G --> H["Practical transcription system<br/>Dialect adaptation, long audio and human review flags"]
    classDef base fill:#e5f0ff,stroke:#235ab0,color:#163660
    classDef learn fill:#e0f2e5,stroke:#25764b,color:#164e32
    class A base
    class E,F learn
```

## The three things you should never confuse

| Concept | Question it answers |
|---|---|
| Adaptation method (M0–M4) | How should the model learn a new dialect? |
| Data budget (15–120 min) | How much labelled audio does it need? |
| Selection strategy (S0–S4) | Which audio recordings should we label? |

These are three separate dimensions of your research.

## Implementation status described in the repository

| Stage | Status |
|---|---|
| Original all-12 model | Completed |
| Held-out data split | Completed |
| Leakage-free Base-10 KenLM | Completed |
| Base-10 training | Code ready; full run pending |
| Feature caching and adapter pretraining | Implementation ready |
| Budget sweep | Smoke-tested |
| Active learning | Smoke-tested |
| Inference notebook upgrade | Implemented |
| SD-FiLM controls and ablations | Pending |

A smoke test simply verifies that the code executes correctly on a small amount of data. It does not establish that the method improves real-world ASR performance.

This guide follows the implementation notes in `improvement.md` where they differ from the earlier proposed procedure. Training experiments have not been independently executed for this explanation.

---

## What is the main contribution of your thesis?

Previously, your work primarily demonstrated that an existing ASR training approach could achieve better results on Bengali regional dialects than the published baseline.

Now, you are investigating a broader and arguably more interesting problem:

**Given a Bengali ASR model that already understands several dialects, how can we extend it to an unfamiliar dialect without requiring a large amount of expensive, manually transcribed speech?**

SD-FiLM is one proposed solution. Active learning is a way of reducing the data collection burden. The budget sweep is the experimental framework that determines whether these solutions actually work.

That is the central story connecting your entire thesis.
