<!--
DRAFT. Not for merge until ZONOS3-Small is released.
- Part 3.3 (drafting ZONOS3-Small) is a placeholder outline; its results are added after release.
- Model names, commands and the author line are marked TODO(release). New figures are marked TODO(figure).
- Figures copied from PR 315 and PR 322 sit in images/ next to this file.
-->

# ZONOS3-Small on SGLang-Omni: One 61B Speech Model, a Faster Engine, and Drafts Trained for It

*Zyphra & SGLang-Omni Team* <!-- TODO(release): confirm author line and contributor names -->

## TL;DR

- **The model.** ZONOS3-Small is Zyphra's 61.4-billion-parameter mixture-of-experts model for speech and text. One checkpoint transcribes, chats, translates, captions sounds and clones voices, and SGLang-Omni serves all of it through one OpenAI-compatible server.
- **The engine.** Five changes to the decode loop raise English SeedTTS voice cloning throughput at 16 concurrent requests by **14.71% on one H200** and **13.62% on two H100s** (streaming).
- **Speculative decoding.** We trained draft models for ZONOS3-Small's text output with the same pipeline we use across speech and omni models, and served one in an SGLang-Omni prototype for chat and transcription. *Results will be added after the model's release.*

Most of this post is about the third point, and especially about how the drafts are trained.

> **Deep dives.** The engine work is covered in full in [ZONOS3-Small on SGLang-Omni](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322). Speculative decoding across 15 speech and omni models, including the under-load analysis and the arithmetic behind it, is in [The Architecture Decides: Speculative Decoding for Speech and Omni Models](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315). <!-- TODO: swap PR links for the merged post links -->

## 1. The Model

ZONOS3-Small has 61.4 billion parameters and 48 layers with a hidden size of 2,560.

- **Layers.** In each group of four, three Gated DeltaNet (GDN) layers keep a running summary of earlier positions, and the fourth uses full attention to look up individual positions.
- **Experts.** The first layer has a dense feed-forward network. In each of the other 47, a router sends every position to 8 of 256 experts.
- **Tasks.** Its chat format lets a user mix text and audio in one turn. The same checkpoint does speech synthesis, transcription, translation, audio chat, captioning and sound generation.

### One step, one row

Each decode step appends one **row** to the sequence. A row is either a text token or an audio row of 10 codes, one from each of 10 codebooks of 4,096 entries. The codec runs at 15 frames per second at 44.1 kHz. Codebooks are delayed by one step each, so the ten codes in one audio row belong to ten different frames:

<div align="center">
  <img src="images/zonos3-small-delayed-rows.svg" alt="Codebook 0 starts frame 0 on row 0. Codebook 9 finishes it on row 9, just as codebook 0 starts frame 9." width="90%">
</div>

The same recording costs different amounts depending on the task. Eight seconds of audio is 120 codec frames. For transcription, the reference encoder packs eight frames into each input row, so the recording takes 15 rows. For voice cloning it packs only two, so the recording takes 60.

### Three facts that matter for drafting

Speculative decoding (Part 3) depends on three properties of this architecture. We name them here because each one shapes the draft:

1. **A text row is more than a text token.** A text row's embedding and its logits both come from model-specific parts, so a draft for text has to use the model's own text embedding and text head.
2. **There is no residual stream.** ZONOS3-Small uses **block attention over residuals (block AttnRes)**: each layer's token mixer reads a learned mix of the completed blocks and the running sum of the current block. Drafts like EAGLE-3 and DFlash normally read the residual stream at a few layers. Here there is no single stream to read, so we had to decide what a "layer feature" is.
3. **An audio row is ten sampled codes.** A drafted audio row is accepted only if all ten codes match.

## 2. The Engine

Every row runs all 48 layers, and every audio row samples ten codes. Small costs per layer add up over a sentence, so we optimized the decode loop piece by piece, measuring each change on complete voice cloning requests (audio preprocessing and waveform synthesis included).

| Part of the decode loop | What we changed | Measured alone |
|---|---|---|
| Row preparation and feedback | Copy complete rows in one pass; fuse the three embedding lookups into one kernel | +1.45% streaming, one H200 |
| Expert routing | One GPU program per row; skip a normalization that cancels out | +2.08% non-streaming, two H100s |
| Expert execution | Tune `FusedMoE` tiles for 8–32 rows | +1.76% streaming, one H200 |
| Block AttnRes | Reuse loaded tiles across reductions; one reduction instead of five; fold in the residual addition | +1.17% streaming, two H100s |
| Audio sampling | Rank a checked shortlist of 256 codes instead of all 4,096; update the repetition window in one step | +0.66% from the repetition window, one H200; the shortlist alone within noise |
| CUDA Graph replay | Capture more batch sizes, so a shrinking batch pads fewer rows | p99 4.71 s → 3.81 s, one H200 |

On English SeedTTS voice cloning at 16 concurrent requests, the final server is faster than the baseline by:

| Hardware | Non-streaming | Streaming |
|---|---:|---:|
| One H200 | +14.43% | +14.71% |
| Two H100s | +12.66% | +13.62% |

Each row of the first table is its own comparison, so the percentages do not add up to the final gain. Word error rate stays low: the highest filtered WER in the final runs was 1.86% on two H100s and 1.84% on one H200. None of these runs uses speculative decoding. The [engine deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322) has the kernels, the absolute throughput and the p99 latencies.

## 3. Speculative Decoding

### 3.0 A short primer

A model writes one token per decode step, and at small batch sizes each step is bound by reading the weights from memory, not by arithmetic. **Speculative decoding** uses the spare arithmetic: a small **draft** model guesses the next few tokens, and the full model, the **target**, checks all of them in one forward pass. The round keeps the guesses up to the first one the target disagrees with and adds the target's own token there. Under greedy decoding the output is identical to decoding without a draft.

<div align="center">
  <img src="images/spec-decode-round.svg" alt="One speculative round: the draft guesses four tokens, the target accepts two, rejects the third and discards the fourth, and adds its own token." width="90%">
</div>

The average number of tokens a round keeps, counting the target's own, is the **accept length**. A rule of thumb sets the speedup:

> **decoding speedup ≈ accept length ÷ round cost**, with the round cost counted in plain decode steps.

The draft speeds up only decoding, so the share of a request spent decoding dilutes the end-to-end gain. The drafts in this post come in three kinds:

- **EAGLE-3-style:** a small head reads the target's hidden states and guesses one token per pass, feeding each guess back for the next.
- **DFlash:** a few-layer model reads hidden states from several target layers and fills a whole block of positions in one pass.
- **DFlash2:** DFlash plus a selector that re-ranks each position's top candidates from the target's head.

### 3.1 Speculative decoding in SGLang-Omni

Before ZONOS3-Small, we trained and served drafts for 15 speech and omni models. Nine of them now serve a draft by default, with the same output, the same API and no regression from 1 to 16 concurrent requests:

| Model | Draft | Faster at one request |
|---|---|:---:|
| Qwen3-ASR-1.7B | DFlash | 1.67x |
| MOSS-Transcribe-Diarize | DFlash | 1.68x short clips, 2.97x long audio |
| ARK-ASR-3B | DFlash | 2.02x |
| Fun-ASR-Nano | DFlash | 1.42x |
| Fun-CosyVoice3 | DSpark | 1.41x English, 1.54x Chinese |
| Ming-3.0-asr-tiny | DSpark (community) | 1.31x English, 1.16x Chinese |
| Ming-3.0-audio-flash | MTP (bundled) | 1.20–1.26x |
| MiniCPM-o 4.5 | DSpark (community) | 1.16x |
| Nemotron-3.5-Transcribe | MTP (bundled) | 1.21x English, 1.24x Chinese |

Three lessons from that work set up what follows:

- **The architecture decides first.** Five questions about a model's decode loop predict whether a draft will pay: what one step emits, how predictable the next step is, whether the draft can see what the output depends on, how much of a request is decoding, and what a target step costs next to a draft round. The clearest result: models that emit one text token per step accept 3–7 tokens per round, while multi-codebook TTS models, including ZONOS3-Mini, stay at 1.01–1.09 frames per round, below the 1.5 needed to break even.
- **Load changes the answer.** On short inputs the gain shrinks as requests are added, because the draft's per-round cost does not shrink with the batch. On long inputs such as hour-long meetings it grows, because each plain step gets more expensive while the draft's cost is shared.
- **A draft becomes a default only after it passes gates.** It must be faster at one request by more than run-to-run noise, keep the model's accuracy checks, lose no more than 3% throughput or 5% latency from 1 to 16 requests, fail no request the plain server accepts, and run in the model's CI.

The [speculative decoding deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315) has the per-model results, the under-load measurements and the arithmetic from bytes read to speedup.

### 3.2 Training drafts, repeatably

A draft is only as good as its training data and recipe. Across those 15 models we settled on one pipeline, with two recipes for different kinds of target.

<!-- TODO(figure): one-row pipeline diagram: label -> capture features -> train -> score offline -> serve and gate -->

1. **Label with the target's own outputs, through the served path.** The draft learns to predict what *this* target writes, not what a dataset says. We build each training input exactly as the server feeds the target, then check that the target's top choice on the rebuilt input matches the served token (97.9–99.6% across models) before training. The server and a model's reference processor can disagree: Fun-ASR's server keeps an eighth of the audio frames, and prompts differ too.
2. **Capture the features the draft reads.** For ASR models we cache the audio embeddings once and train on the decoder alone.
3. **Train** the draft against those labels.
4. **Score offline** with an exact simulation of greedy rounds on held-out data, per language and per input length.
5. **Serve and gate** (Section 3.1).

**Recipe A: self-labelled drafts for ASR decoders.** Used for Qwen3-ASR (0.6B and 1.7B), Fun-ASR-Nano, ARK-ASR-3B, MOSS-Transcribe-Diarize and Ming-3.0-audio-flash.

- We label 0.9–1.7k hours of licensed audio with the target's greedy transcripts and train a 5-layer DFlash draft with a 48k-token vocabulary and a block of 8.
- Accept length reaches 3.8–5.4 at block 8 (7.1 for Ming-3 at block 16) across 2 to 19 languages. Against published drafts: Qwen3-ASR 5.4 vs 3.5, ARK-ASR 3.8 vs 1.2.
- Long audio needs its own phase. Drafts trained only on short clips collapsed past 30 seconds, to about 1.4 accepted tokens. A second phase on 30–240 s spans fixed it, and the MOSS-TD draft trained on files up to 90 minutes.

<div align="center">
  <img src="images/spec-decode-accept-by-language.svg" alt="Offline accept length by language for each ASR draft" width="90%">
</div>

**Recipe B: fine-tuned drafts for omni thinkers.** Used for Qwen3-Omni-30B-A3B and MiniCPM-o 4.5.

- We start from a public DFlash draft for the base LLM and fine-tune it on 165–170k of the thinker's own answers to text, image and audio prompts.
- A second stage fixes a weak workload without hurting the rest (Qwen3-Omni on GSM8K: 407 → 449 tokens per second).
- Qwen3-Omni transcription reached 1.86x at one request, against 1.63x for the earlier SpeechSpec draft.

**What held across models:**

- **A warm start beats training from scratch,** even when the starting draft accepts about 1.0 on the new target (MiniCPM-o: 4.08 vs 3.49).
- **More data beats more epochs** once held-out accept length stops rising while training accept length still climbs.
- **More accepted tokens are not always faster.** DFlash2 raised offline accept length on Qwen3-ASR-1.7B by 5%, but its full-vocabulary head makes each round read 11% more memory, and served throughput did not improve. On MOSS-TD, where requests are long and decode-heavy, the same change made it 3–8% faster. A draft change pays only where the extra accepted tokens outgrow the extra cost per round.

ZONOS3-Small tests this pipeline harder than any earlier target. It is a 61B model that runs only inside SGLang-Omni, it has no residual stream for the draft to read, and half of what it writes cannot be drafted at all.

### 3.3 Drafting ZONOS3-Small

*This section will be filled in after ZONOS3-Small is released.*

<!-- TODO(release): fill each subsection below with the final run's results. -->

#### What can be drafted

*To come: why we draft text rows (transcription and text chat) and not audio rows.*

#### What the draft reads

*To come: which target features the drafts read in place of a residual stream, and how much they change acceptance.*

#### The data: self-distillation from a 61B target

*To come: how we captured training features inside the server, the data sources and the size of the training set.*

#### Three drafts

*To come: the EAGLE-3-style, DFlash and DFlash2 drafts, their offline accept lengths and estimated speedups.*

#### How much data

*To come: how acceptance grows with training data for transcription and chat.* <!-- TODO(figure): data-scaling chart -->

#### Two fixes, and what did not work

*To come: the training changes that mattered, and the ones that did not help.*

#### The checkpoint

*To come: which checkpoint the drafts were trained and measured on, and what carrying them to the release checkpoint took.*

#### End to end: what a user gets today

*To come: served results for the prototype, against both a matched baseline and the server as it ships, with the gap between them explained.*

#### What's next for ZONOS3-Small drafts

*To come.*

## 4. What's Next

- **Speech output.** We want to measure how soon a listener hears the first audio chunk as more requests arrive. The delayed codebooks also suggest an experiment: a wrong guess in codebook 9 changes a frame's sound but not the next step's input, so a draft might need to guess only the two codebooks that feed back.
- **Drafts in general.** The deep dive's list carries over: soft labels for sampled decoding, adaptive draft length, cheaper DFlash2 rounds, and bigger blocks where verifying is cheap.

## Try It

<!-- TODO(release): fill in the public model repo and confirm the SGLang-Omni build that includes ZONOS3-Small -->

Follow the [SGLang-Omni installation guide](https://github.com/sgl-project/sglang-omni/blob/main/docs/get_started/installation.md), then download the model and the ZONOS3-Mini codec and link them into a serving layout:

```bash
hf download <ZONOS3-Small repo> --local-dir z3small   # TODO(release)
hf download Zyphra/ZONOS3-Mini --include "autoencoder/*" --local-dir z3mini
python z3small/serving/build_layout.py --hf z3small --codec z3mini --out z3small-serving
sgl-omni serve --model-path z3small-serving --port 8000
```

Transcribe a recording:

```bash
curl -fsS http://localhost:8000/v1/audio/transcriptions \
  -F model=zonos3 -F file=@train.wav
```

The [engine deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322) shows voice cloning with the same recording and streaming playback. The speculative decoding prototype is not merged yet.

## Acknowledgments

We thank the Zyphra team for the model and the serving integration, Yuekai Zhang for SpeechSpec and his guidance on the training recipes, and the SGLang-Omni contributors who worked on the runtime, the benchmarks and the drafts. <!-- TODO(release): confirm names -->

## Learn More

- [SGLang-Omni](https://github.com/sgl-project/sglang-omni)
- [ZONOS3-Small on SGLang-Omni: the engine deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322)
- [The Architecture Decides: Speculative Decoding for Speech and Omni Models](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315)
