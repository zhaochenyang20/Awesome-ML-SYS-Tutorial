# The Architecture Decides: Speculative Decoding for Speech and Omni Models

## TL;DR

| Model | Task | Draft | Faster at one request |
|---|---|---|:---:|
| Qwen3-ASR-1.7B | Speech recognition | DFlash | **1.67x** |
| MOSS-Transcribe-Diarize | Transcription with speakers, files up to 90 minutes | DFlash | **1.68x** short clips, **2.97x** long audio |
| ARK-ASR-3B | Speech recognition, 19 languages | DFlash | **2.02x** |
| Fun-ASR-Nano | Speech recognition | DFlash | **1.42x** |
| Fun-CosyVoice3 | Text to speech | DSpark | **1.41x** English, **1.54x** Chinese |
| Ming-3.0-asr-tiny | Speech recognition | DSpark | **1.31x** English, **1.16x** Chinese on one H100 |
| Ming-3.0-audio-flash | Omni (transcription) | MTP, bundled | **1.20–1.26x** on two H200s |
| MiniCPM-o 4.5 | Omni | DSpark | **1.16x** on spoken questions, text answers |
| Nemotron-3.5-Transcribe | Speech recognition | MTP, bundled | **1.21x** English, **1.24x** Chinese |

Every model in this table serves its draft by default in SGLang Omni, with the same output, the same API and no regression from 1 to 16 concurrent requests on the GPU it was gated on. Speedups are requests per second with the draft divided by without it, on one H200 unless noted. Two of the nine drafts are MTP layers that ship in the model's checkpoint, and two are community DSpark drafts (MiniCPM-o by Qun1023, Ming-3.0-asr-tiny by wirybeaver); we trained the other five, and this post describes how. Two more drafts we trained, for Whisper large-v3 and Qwen3-Omni's thinker, are faster on their main workloads but stay opt-in; [From Drafts to Defaults](#from-drafts-to-defaults) says why.

Speech and omni models (models that listen, speak, or both) generate their output one token at a time, where a token is a small piece of text or audio, and that is slow. **Speculative decoding** makes it faster without changing the output: a small, cheap model guesses several tokens ahead, and the big model checks all the guesses at once. This post asks when that trick works for speech models, and finds that the answer depends mostly on how the model is built.

**Reading guide.** New to this? Read [What Speculative Decoding Is](#what-speculative-decoding-is), then [Five Questions to Ask of a New Model](#five-questions-to-ask-of-a-new-model). Come back to the training sections, [Under Load](#under-load-where-the-gain-goes) and the appendix once those make sense. Stuck on a word? See the [glossary](#a7-glossary).

## Introduction

Speculative decoding lets a small draft model guess the next few tokens and the full model check all of them in one forward pass, so one pass of the full model yields several tokens instead of one, with exactly the same output. We trained drafts for 15 speech and omni models served by SGLang Omni. The main lesson: the model's architecture decides whether drafting is effective, before any draft is trained.

- **It works when a decode step emits one text token.** Every LLM-based ASR model and omni thinker we tried accepted 3–7 tokens per round on transcription, and 2–3 on open chat. ASR models serve 1.4–2.0x faster at one request, and MOSS-Transcribe-Diarize on long meetings 2.4–3.0x: a 77-minute file went from 99 s to 34 s.
- **It fails when a step emits a frame of audio codes.** On five multi-codebook TTS models, a frame of 10–33 codes must match in full, and the best drafts kept 1.01–1.09 frames per round against about 1.5 to break even. CosyVoice3, which emits one speech token per step, gets 1.4–1.5x.
- **Five questions predict the result for a new model:** what one decode step emits, how predictable the next step is, whether the draft can see what the output depends on, how much of a request is decoding, and what a target step costs next to a draft round.
- **Under load, short inputs can lose their gain; long ones do not.** Once the verify pass, which carries 8 tokens per request, has enough tokens to be bound by compute instead of memory, checking 8 tokens costs about 8 plain steps and the draft loses. Before that point the gain can shrink for other reasons: Qwen3-ASR on short clips drops from 1.67x at one request to 1.14x at 16, mostly because the draft's host work grows with the batch. MOSS-TD meetings never reach that point, at any batch size: each meeting brings about 4 GB of KV cache to read per step, and the verify pass does only about 18 operations per byte of it, an eleventh of what an H200 needs to become compute-bound. Memory fills first instead, at about 20 meetings. Their gain rises from 3.3x at one meeting to about 3.9x at 8 to 24 meetings at once and holds at 3.8x at 32, because each meeting's long KV cache makes every plain step slower as meetings are added, while the draft's fixed cost is shared across more of them.
- **We share what we learned about training drafts.** Our main change was to train each draft on the target's own outputs, built from the same input the server feeds the target. Compared with [SpeechSpec](https://github.com/yuekaizhang/SpeechSpec)'s drafts, Qwen3-Omni transcription is 1.86x faster instead of 1.63x, and CosyVoice3 1.41x instead of 1.15x in English.

## What Speculative Decoding Is

### One Token per Read of the Model

A language model writes one token at a time. It first processes the whole prompt in one pass (the **prefill**), then runs one **decode step** per output token. Each step runs the whole model and also reads the **KV cache**, the attention keys and values stored for every earlier token. At small batch sizes the step is bound by memory bandwidth, not arithmetic: the GPU reads every weight from memory, and the math on one token finishes long before the next layer's weights arrive. Qwen3-ASR-1.7B's decoder holds 3.4 GB of weights in bf16. At an H200's 4.8 TB/s, reading them takes at least 0.7 ms, and a decode step at one request takes 1.5 ms. Running eight tokens through the same pass reads the same weights once, so it costs little more than running one.

### Guess, Then Check in One Pass

Speculative decoding puts that spare compute to use (Leviathan et al., 2023; Chen et al., 2023). Each round has three steps:

1. A small, cheap **draft** guesses the next few tokens.
2. The full model, the **target**, runs one forward pass over all the guesses and computes its own choice at every position.
3. The round keeps the guesses up to the first one the target disagrees with, and adds the target's own token at that position. Everything after the first miss is discarded.

<div align="center">
  <img src="images/spec-decode-round.svg" alt="One speculative round on a transcript: the draft guesses nine, on, Monday, morning; the target accepts nine and on, rejects Monday and discards morning; the round keeps nine, on and the target's own token Tuesday" width="90%">
</div>

A round always yields at least one token, the one the target would have written alone, and at most one more than the number of guesses. The average number of tokens a round keeps, counting the target's own, is the **accept length**. The round above has an accept length of 3: two accepted guesses and the target's token.

### Why Checking Is Nearly Free

<div align="center">
  <img src="images/spec-decode-one-read.svg" alt="Four plain decode steps take 6.1 ms for four tokens; one draft round of a draft pass, a verify pass and the rest takes 3.1 ms and keeps 4.5 tokens on average" width="90%">
</div>

On Qwen3-ASR at one request, a verify pass over 8 tokens (the last kept token and 7 guesses) takes 1.2–1.3x the GPU time of a plain step, because it reads the same weights. Add the draft's own pass and the bookkeeping around both (writing the draft's cache, placing positions, accepting tokens, scheduling), and a round costs about two plain steps. It keeps 4.5 tokens on average, so decoding runs about 2.2x faster.

### Same Output

Under greedy decoding, the target accepts a guess only when it equals the token the target would have picked, so the text is identical to decoding without a draft. With sampling, each guess is accepted with probability min(1, p_target / p_draft), and the first rejected position is resampled from a corrected distribution, so the output still follows the target's distribution exactly. Every gain in this post is lossless in that sense.

### What Sets the Speedup

Three things decide how much sooner a request finishes:

- **Accept length:** how many tokens a round keeps. It depends on how predictable the target's next tokens are and how closely the draft has learned the target.
- **Round cost:** what a draft round costs, counted in plain decode steps. The verify pass is cheap only while a step is bound by reading memory, and the draft pass and bookkeeping add their own cost to every round.
- **Decoding share:** how much of the request is decoding. A draft speeds up only decoding; an audio encoder, a prefill or a wait in a queue takes as long as before.

The first two combine into one rule of thumb: **decoding speedup ≈ accept length ÷ round cost**, with the cost counted in plain decode steps. In the example above, 4.5 tokens per round at a cost of about 2 steps gives about 2.2x. The third factor then dilutes it: if decoding is only 70% of a request, a 2.2x faster decode makes the whole request about 1.6x faster, since the other 30% takes as long as before (this matches the 1.67x measured for Qwen3-ASR at one request; [A.6](#a6-from-bytes-read-to-speedup) walks through the arithmetic).

The five questions later in this post are these three factors, asked of a model's architecture.

### Kinds of Drafts

- **A smaller model of the same family,** such as distil-large-v3 drafting for Whisper large-v3. It needs no new training, but it is a second full model with its own cache and its own prefill.
- **Heads that read the target's hidden states (the internal vectors each layer produces) and guess one token per pass.** Multi-token prediction (MTP) heads ship with some models (Ming-3.0-audio-flash has one), and EAGLE-3 is trained separately. Each guess is fed back for the next, so k guesses take k draft passes.
- **DFlash** (Chen, Liang and Liu, 2026): a small model of a few layers, given hidden states from several target layers, fills a whole block of positions in one pass. Its guesses do not see one another, which keeps drafting cheap but makes later guesses miss more often.
- **DSpark** (Cheng et al., 2026) adds a small head that links each guess to the one before it, and **DFlash2** adds a selector that picks the guesses from each position's top candidates.

Most drafts in this post are DFlash drafts with 5 layers, a 48k-token output vocabulary and a block of 8: the last kept token plus 7 guesses. A block of 16 makes 15 guesses.

## Speech and Omni Models as Targets

SGLang Omni serves models whose decode loops look different from a chat LLM's:

- **LLM-based ASR** (Qwen3-ASR, Fun-ASR-Nano, ARK-ASR, MOSS-Transcribe-Diarize): an audio encoder (a model that turns audio into vectors) produces embeddings that sit in the decoder's input sequence, and an LLM decoder writes the transcript one text token at a time.
- **Encoder-decoder ASR** (Whisper): the decoder does not hold the audio in its own input sequence. At each step it looks the audio up in the encoder's output through cross-attention instead.
- **TTS:** a language model emits audio codes. Most models emit a frame of 10–33 codes per step, one per codebook. CosyVoice3 emits one speech token per step and leaves the acoustic detail to a flow-matching model and a vocoder (models that turn the tokens into the final audio waveform) after the loop.
- **Omni models** (Qwen3-Omni, MiniCPM-o, Ming-3.0-audio-flash): a thinker LLM reads text, images and audio and writes text; a talker turns that into speech.

| Model type | What one decode step emits | What feeds back into the next step |
|---|---|---|
| LLM-based ASR, omni thinker | One text token | That token |
| Multi-codebook TTS | A frame of 10–33 codes | The sum of all the codes' embeddings |
| CosyVoice3 | One speech token | That token |

## Setup

The goal was a lossless speedup for each model SGLang Omni serves, from a draft trained only on data that allows commercial use.

- **What counts as success:** faster than no draft at one to sixteen requests at a time, the same accuracy, and the same output under greedy decoding.
- **Models:** 9 with drafts trained (6 ASR models and 3 omni thinkers) and 5 multi-codebook TTS models attempted, from late October to early November 2026, on 1–4 H100 or H200 GPUs per run. CosyVoice3 got a retrained DSpark draft afterwards.
- **Drafts:** DFlash for most models, a fine-tuned distil-large-v3 for Whisper, and DSpark for CosyVoice3.
- **How we measured:**
  - Offline accept length: an exact simulation of greedy rounds on held-out audio, per language and per audio length.
  - Served speedup: fresh servers, prefix cache off (so no request benefits from another's cached work), alternating draft and no-draft runs, and audio no run had seen before.
  - Accuracy: WER and CER (word and character error rate) on SeedTTS, each model's own CI (automated test) sets, and diarization error (mistakes in who-spoke-when labels) for MOSS-TD.
  - Same output: draft against no draft at one request at a time, next to no draft against itself, since greedy output already varies with batch size.

## Five Questions to Ask of a New Model

| Question | Drafting likely pays when | Likely fails when | Evidence |
|---|---|---|---|
| What does one decode step emit? | One token from one stream | A frame of 10–33 codes, fed back together as one input | Text-token models accept 3–7 per round; TTS 1.01–1.09 frames |
| How predictable is the next step? | Transcription, or greedy text | Codes sampled at temperature 0.8–1.7, 2–3.5 nats each | Transcripts accept 3.8–7.1, chat 2.3–2.9, codes about 1 |
| Can the draft see what the output depends on? | The input sits in the decoder sequence | The input arrives through cross-attention the draft does not read | Whisper: DFlash 3.3, a draft that reads the audio 5.5 |
| How much of a request is decoding? | Most of it, 70% or more | Under half: a heavy encoder, a codec, or a few-token answer | Fun-ASR's 70-layer encoder holds it near 1.4–1.5x; Qwen3-Omni's few-token answers run slower |
| What does a target step cost next to a draft round? | An expensive step (a large target, or long audio whose KV cache dominates), where verifying 8–16 tokens costs about one step | A tiny step: a 0.15 ms TTS inner pass against about 1 ms per draft round | Ming-3 (125B MoE) gains at block 16; MOSS-TD meetings reach 3.85x at 16 requests; a Qwen3-TTS inner draft gains 14% at one request and nothing from 4 |

The results, grouped by architecture:

| Architecture | Models | Accept length | Speedup at one request | Verdict |
|---|---|---|---|---|
| LLM-based ASR | Qwen3-ASR 0.6B and 1.7B, Fun-ASR-Nano, ARK-ASR-3B | 3.8–5.4 | 1.4–2.0x | Works |
| Long-form ASR | MOSS-Transcribe-Diarize | 5.0 | 1.7x short, 2.4–3.0x long | Works |
| Large MoE audio model | Ming-3.0-audio-flash | 7.1 at block 16 (5.3 at block 8) | 1.6x on transcription | Works on transcription |
| Omni models' thinkers | Qwen3-Omni, MiniCPM-o 4.5 | 2.3–2.9 chat, 6.1 transcription | 1.1–2.0x chat, 1.9x transcription | Works, except on few-token answers |
| Encoder-decoder ASR | Whisper large-v3 | 3.3 DFlash, 5.5 audio-reading draft | 1.3–1.7x | Needs a draft that reads the audio |
| Multi-codebook TTS | Zonos3-Mini, Qwen3-TTS, MOSS-TTS, MOSS-TTS-Local, Fish S2 Pro | 1.01–1.09 frames per round | Slower, or at most 14% faster | No-go |
| Single-stream TTS | Fun-CosyVoice3 | About 3 | 1.4–1.5x | Works |

### 1. What Does One Decode Step Emit?

One text token per step drafts well. A frame of codes does not, because a frame is accepted only if every code in it is.

- **Text-token models:** every ASR model and omni thinker accepted 3–7 tokens per round on transcription, and 2–3 on open chat.
- **Multi-codebook TTS:** Zonos3-Mini, Qwen3-TTS, MOSS-TTS, MOSS-TTS-Local and Fish S2 Pro emit 10–33 codes per step, and the next step's input is the sum of all their embeddings. A drafted frame therefore passes only if every code in it passes.

**Why a frame almost never passes.** If a frame's 10 codes were independent, the frame would pass only when every code does:

| Each code accepted | Whole frame of 10 codes accepted |
|---|---|
| 50%, about where Zonos3's codes are | 0.1% |
| 80% | 11% |
| 90% | 35% |
| 94% | 54%, enough for about 2 frames per round |
| 99% | 90% |

Zonos3's first drafted frame passes 5.5% of the time. That is more than 0.1% because codes within a frame are correlated, but far below the 54% that 2 frames per round would need. Appendix A.2 shows how 54% per frame becomes about 2 frames per round.

<div align="center">
  <img src="images/spec-decode-tts-frames.svg" alt="Frames per round with 4 drafted frames on five multi-codebook TTS models: every trained lossless draft stays at 1.01 to 1.09, below the 1.5 break-even; relaxed lossy acceptance reaches 1.59 on Zonos3; a perfect draft reaches 4.94 to 4.96" width="90%">
</div>

*Every trained lossless draft stays at 1.01–1.09 frames per round, below the 1.5 break-even; only relaxed acceptance, which changes the audio, gets past it on Zonos3. Offline simulation with 4 drafted frames per round on each model's evaluation prompts. Appendix A.3 explains why a perfect draft sits just under 5.*

The simulation itself is not the limit: a perfect draft reaches 4.94–4.96. The trained drafts barely beat copying the last hidden state, and changing the draft's design moved Zonos3 by less than 0.1 frame:

| Draft on Zonos3-Mini | Frames per round |
|---|---|
| Copy the last state | 1.015 |
| An MLP | 1.046 |
| The MLP with the 9 previous frames | 1.068 |
| 2-layer attention over the last 16 steps | 1.083 |
| The same with middle-layer features | 1.093 |
| Early exit through 3–9 of the target's own 11 layers, with a trained adapter | 1.028–1.035 |

Early exit does worse than a separate draft because the last layers decide the fine acoustic codes.

- **Better codes, same frame:** middle-layer features raised per-code overlap on the fine codebooks from 39–44% to 47–56%. The first drafted frame's acceptance only went from 5.5% to 6.1%, because one poorly predicted code still gets the whole frame rejected.
- **Trees do not help:** two candidates for each of 10 codes is already 1,024 candidate frames per drafted frame.
- **Relaxed and hybrid acceptance:** passing a code if it is in the target's top-k, on all codebooks or only the fine ones, reaches 1.01–2.08 frames per round, but changes the audio. Even 2.08 works out to about 1.25x on the decode loop and 1.15x end to end.

**Where TTS still works: CosyVoice3.** It keeps exactly one token stream inside the decode loop.

- **One token per step:** a Qwen2.5-0.5B language model emits one speech token from a 6,561-entry vocabulary, 25 per second of audio.
- **The acoustic detail is made after the loop:** flow matching and a vocoder turn the tokens into audio. They never feed back, so the draft never has to predict them.
- **Acceptance is per token, not a product:** the draft has to match one sampled token from a narrow distribution (temperature 0.7, top-k 20, top-p 0.8), not 10 independent codes.
- **Result:** a DSpark draft accepts about 3 tokens per round with CosyVoice3's exact sampler, so the output keeps the same distribution. Served on one H200 it is 1.41x faster at one request in English and 1.54x in Chinese, against 1.15x and 1.47x for SpeechSpec's DSpark draft, which it builds on, and it is now on by default.
- **The rule for a new TTS model:** look at what feeds back into the next step. One token is draftable; a sum of many sampled codes is not.

### 2. How Predictable Is the Next Step?

The more the output is pinned down by the input, the longer the accepted run.

- **Transcription** is nearly determined by the audio: 3.8–7.1 accepted tokens (ASR models 3.8–5.4 on short clips, Qwen3-Omni transcription 6.1, Ming-3 7.1). Ming-3's draft proposes 15 tokens per round where the others propose 7; at block 8 it accepts 5.3, in line with the rest.
- **Chat** has more valid continuations: 2.3–2.9 on the omni thinkers (2.7–2.9 on MT-Bench).
- **Sampled TTS codes are hard to predict by design:**
  - **Broad distributions:** Zonos3 samples at temperature 0.8 with top-k 50. Its target entropy (how spread out the model's choice is; higher means harder to guess, here measured in nats) is 2.58 nats on the semantic codebook and 3.0–3.5 nats on the nine acoustic codebooks. 3.5 nats is about as uncertain as a uniform pick among 33 codes (Appendix A.4). All four other models sit at 2–3.3 nats per code, and MOSS-TTS-Local samples at temperature 1.7.
  - **Even trained drafts stay far off:** on Zonos3 the best draft's KL divergence from the target is still 1.1–1.9 nats per codebook (Appendix A.4 turns this into acceptance).
  - **A lower temperature does not help:** lowering Zonos3's temperature made exact acceptance worse (1.078 frames per round at 0.8, 1.045 under greedy). It also broke generation: runaway outputs rose from 7% at 0.8 to 52% at 0.6 and 94% under greedy. The model needs its sampling noise.
  - **Sampling alone is not the problem:** CosyVoice3 samples too, but one token from its top 20, and still accepts about 3 per round.

### 3. Can the Draft See What the Output Depends On?

A DFlash draft reads the target's decoder hidden states. If the input sits in the decoder sequence, the draft sees it. If it arrives through cross-attention, the draft sees it only indirectly, through its effect on the decoder's hidden states.

- **Decoder-only ASR models and thinkers** keep the audio embeddings in the decoder sequence: 3.8–7.1.
- **Whisper** keeps the audio in the encoder. Its DFlash draft stopped at 3.3, and more epochs only memorized the labels: training accept rose from 3.9 to 5.0 while held-out stayed flat.
- **A draft that reads the audio fixes it.** distil-large-v3 has its own cross-attention. Fine-tuned on the same labels, it accepts 5.5 in four languages against 1.4 for the published English-only version, and serves 1.3–1.7x faster at one request, depending on the host (1.69x in English on an H100 node).

### 4. How Much of a Request Is Decoding?

A draft only speeds up decoding. Whatever else the request does stays the same.

- At one request, decoding takes 56–93% of the time on the models we profiled, so an accept length of 5 turns into 1.4–2.4x.
- **Heavy encoder:** Fun-ASR-Nano's 70-layer audio encoder keeps its gain near 1.4–1.5x at the accept lengths drafts reach; with decoding 56% of a request, even a free draft could not pass about 2.3x.
- **Long outputs:** MOSS-TD transcripts run up to 50k tokens, so decoding dominates and the gain grows with length (1.7x on short clips, up to 3.0x on long audio; a 77-minute file went from 99 s to 34 s).
- **Few-token answers:** on MMSU, a multiple-choice audio benchmark whose answers are a few tokens long, every draft setup we tried on Qwen3-Omni's thinker was slower than no draft at some load from 1 to 16 requests: SpeechSpec's DFlash and EAGLE-3 at 0.76–0.94x, and our own draft at 0.90–1.00x, accepting 1.11 tokens per round. An answer of one to three tokens leaves nothing for the draft to save, while the draft's prefill and a multi-token verify still cost extra. On transcription the same model is 1.9x faster.
- **TTS, from earlier profiling:** the autoregressive loop is 85% of a Qwen3-TTS request at 1 request and 74% at 16, and 71% and 89% on Zonos3-Mini.

<div align="center">
  <img src="images/spec-decode-decode-share.svg" alt="Share of request time spent decoding at 1 and 16 requests: MOSS-TD meetings 93 to 98 percent, Whisper 72 to 82, ARK-ASR 72 to 60, Fun-ASR-Nano 56 at both, Qwen3-ASR 70 to 38" width="90%">
</div>

*MOSS-TD meetings and Whisper stay mostly decoding under load, while Qwen3-ASR falls from 70% to 38%. Measured on SGLang Omni main, one H200, without a draft: SeedTTS English, 666 clips sent once each, one pass at 1 and 16 requests; MOSS-TD on 16 AISHELL-4 meetings. Share = 1 − mean first-text time / mean latency.*

### 5. What Does a Target Step Cost Next to a Draft Round?

A draft round adds about a millisecond at one request, and more under load. It pays when a target step is expensive and checking many tokens costs about as much as checking one.

- **Large target:** on Ming-3's 125B MoE thinker, verifying is nearly free, so a bigger draft pays: block 16 with 8 layers reached 7.1 accepted tokens, against 5.3 at block 8.
- **Tiny steps:** drafting codes within a TTS frame halves the inner passes offline (Qwen3-TTS 15 to 6.5). But a pass costs about 0.15 ms against about 1 ms per draft round, so the first prototype was 1.7x slower. Fusing each round into a few GPU launches made the code predictor 1.30x faster without changing the output, but that is only 14% more requests per second at one request and 1–2% at four.
- **Under load, on short inputs:** batching makes each plain step cheap per token, while the draft's cost per round does not shrink (see the next section). Fish S2 Pro's tree draft was 7.9% faster at one request and 12.6% slower at 16, and most of the one-request gain came from merging a wasted first pass and compiling the fast AR, neither of which needs a draft.
- **State that grows with every guess:** Ming-3.0-audio-flash's thinker uses linear attention in five of every six layers. Verifying a block keeps that layer's recurrent state for every drafted token of every request, so memory, not speed, limits the draft. On two H200s, its block-16 DFlash draft at first started with 8 running requests but not 16, until #4220 replaced the per-token state with a short ring (it now starts with 32), and the model's own one-token MTP head starts with 32 but not 64. For a hybrid or state-space target, check the draft's memory at the batch sizes you will serve, not just its speed.

## Under Load: Where the Gain Goes

On short inputs, every draft eventually stops helping as requests are added. The verify pass checks 8 tokens per request, so at 16 requests it carries 128 tokens, and at some batch size it does enough arithmetic to be bound by compute instead of memory. Past that point checking 8 tokens costs about 8 plain steps, and the draft is slower than no draft. Qwen3-ASR's verify pass starts to approach that point past 32 requests (see What a Round Costs).

Below that point, a draft round costs about one plain decode step plus an add-on: the draft pass and host work. Whether the gain shrinks or grows as requests are added depends on which of the two grows faster. On short clips the add-on grows faster and the gain shrinks. On long meetings the plain step grows faster, so the gain rises.

On long meetings the verify pass never becomes compute-bound, however many meetings are served (What a Round Costs works it out). The limit is memory instead. A meeting starts at about 30k tokens of audio and reaches about 40–53k by its last word, so with the draft an H200's KV cache (938k tokens) holds about 20 at full length. To push past that, we ran the 20 AISHELL-4 meetings twice each (40 requests, the copies made distinct so no cached audio is reused) on one engine, on SGLang Omni main of December 3, which overlaps the draft by default. The chart below is from November, without overlap, and stops at 16.

| Meetings at once | 1 | 2 | 4 | 8 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| No draft, audio seconds per second | 64 | 90 | 99 | 114 | 132 | 120 | 127 | 133 | 133 |
| Draft, audio seconds per second | 208 | 321 | 367 | 440 | 509 | 473 | 499 | 508 | 508 |
| Gain | 3.25x | 3.56x | 3.71x | 3.87x | 3.85x | 3.94x | 3.93x | 3.82x | 3.81x |

The gain rises by smaller steps (+0.31, +0.15, +0.16) and levels off at about 3.9x from 8 meetings; it never turns down toward 1x. Both sides keep growing up to 16 meetings, then level off: without the draft from 99 to 132 audio seconds per second, with it from 367 to 509, because each cache read now yields about 4 accepted tokens. Past 16, extra meetings only wait: the 95th-percentile request time doubles from 86 s at 16 meetings to 168 s at 32, and from 20 meetings the server runs out of cache and sends requests back to the queue (57–59 times across 20–32 meetings with the draft, 44 without, whose cache is 9% larger). The dip at 20 on both sides comes from 40 requests splitting into exactly two waves; the gain does not dip.

MOSS-TD on short clips (the 800 clips of movies800times, about 360 tokens of context each) follows the short-input shape without reaching a loss: about 1.7x at one request, 1.4–1.5x at 8 and 16, then 1.3–1.4x from 32 to 512, and 1.25x with all 800 clips in flight. Its decoder is too small for the verify pass to become compute-bound (What a Round Costs).

Counted by how many meetings were decoding together, the December 3 run on 20 meetings rose from 3.8x alone to 4.1x at 5–8, 4.3x at 9–16 and 4.45x at 17–20.

<div align="center">
  <img src="images/spec-decode-gain-by-load.svg" alt="Draft throughput gain by requests served at once: MOSS-TD long meetings rise from 2.39x to 3.52x at 16; Qwen3-ASR falls from 1.67x to 0.97x at 64; Qwen3-Omni, MiniCPM-o and CosyVoice3 hold or fall slowly" width="90%">
</div>

*From 1 to 16 requests the gain shrinks or holds on short inputs, and grows on long meetings. Qwen3-ASR (SeedTTS English, each clip once) and MOSS-TD (16 AISHELL-4 meetings) measured on one H200; MiniCPM-o, CosyVoice3 (language-model throughput by batch size) and Qwen3-Omni from earlier runs.*

### One Request, Start to Finish

Following single requests shows where the time goes. Alone, a Qwen3-ASR clip is done 1.7x sooner with the draft, because only decoding changes. Among 16 requests the draft still cuts decoding 2.5x, but the clip first waits 57–67 ms for its prefill, which the draft does not shorten, so it is done only about 1.2x sooner. A MOSS-TD meeting is more than 90% decoding, so a 2.7x and 3.8x faster decode makes it done 2.4x sooner alone and 3.4x among 16. Appendix A.5 has the per-request timelines and phase tables.

### What a Round Costs

We timed every decode step on one H200 for the two extremes: Qwen3-ASR on short clips, and MOSS-TD on 30–45 minute meetings with about 37k tokens of context per request. A round is a draft pass, a verify pass over 8 tokens per request, and the bookkeeping around them.

<div align="center">
  <img src="images/spec-decode-round-cost.svg" alt="A plain decode step against a draft round by batch size: on Qwen3-ASR short clips a round costs 2 to 3 plain steps and decoding gains 1.4 to 2.2x; on MOSS-TD meetings a round costs 2.0 steps alone and 1.3 among 9 to 16, and decoding gains 2.6 to 4.1x" width="90%">
</div>

*On short clips a round costs 2–3 plain steps; on busy meetings only 1.3. Probe timing of every decode step on one H200: Qwen3-ASR as served (overlapped draft) on SeedTTS English, MOSS-TD (synchronous draft) on 16 AISHELL-4 meetings. A plain step is the wall time of one step without the draft; verify and draft passes are GPU time; the rest is the round's wall time minus both. These medians come from a separate profiling run, so they differ somewhat from the per-request run above.*

**The verify pass costs about one plain step.** Checking 8 tokens per request took 1.2–1.3x the GPU time of a one-token step on Qwen3-ASR from 1 to 32 requests, and 1.0–1.2x on MOSS-TD from 1 to 16. Only past 32 requests did Qwen3-ASR's verify reach 1.7x a plain step's GPU time (4.3 against 2.6 ms), as 300–500 tokens per pass start to use real compute. So the verify pass is not what separates the two models; what a plain step spends its time on is.

<div align="center">
  <img src="images/spec-decode-reads.svg" alt="How much of a plain step and a draft round is reading memory: a round reads about 1.2 times a plain step's bytes on both models; on busy MOSS-TD meetings most of the time is reading, on Qwen3-ASR clips most is everything else" width="90%">
</div>

*A round reads about 1.2x a plain step's bytes on both models; only on busy meetings does its time follow, at 1.3 steps, while on clips it takes 2–3. Bytes from the model shapes in bf16: decoder weights (3.4 GB Qwen3-ASR, 1.2 GB MOSS-TD), the KV cache (112 KB per token; about 90 tokens per clip and 37k per meeting) and, in a round, the draft too (0.7 and 0.3 GB of weights, 20 KB of cache per token).*

Appendix A.6 works through these two charts as numbers, from the bytes each step reads to the end-to-end speedup.

**Why the gain usually shrinks (Qwen3-ASR, a 1.7B decoder on short clips):**

1. **The plain step barely grows.** Matrix multiplies take 71% of a step's GPU time and attention 12%. A plain step takes 1.52 ms at one request and 1.76 ms at 9–16, so no-draft throughput climbs steeply with the batch: 29 requests per second at 1, 199 at 16, 367 at 64.
2. **The rest of the round grows.** Writing the draft's cache, placing the drafted tokens, accepting tokens and scheduling are host work that grows with the batch. Qwen3-ASR overlaps its rounds by default (the CPU prepares the next round while the GPU runs the current one), but the GPU still waits on the host: it is busy 56% of the time at 1 request and 41% at 16 with the draft, against 81% and 76% without. Overlap helps the no-draft server far more: it is 40% faster at 1 request, while an overlapped draft is within 3% of a synchronous one up to 16 requests.

**Why MOSS-TD gains more from 1 to 16 requests (a 0.6B decoder on meetings):**

- **Its decode step is bound by the KV cache, not the weights.** Attention is 49% of a step's GPU time at 1 request and 92% at 16.
- **That read cannot be shared,** so the plain step grows by about 1 ms per request, and no-draft throughput only doubles between 1 and 16 requests.
- **The verify pass never becomes compute-bound on meetings.** For the draft to lose, two things would have to hold at once: that many meetings would have to fit in memory, and the verify pass would have to do enough arithmetic per byte it reads to be bound by compute. On meetings the second never holds, whatever the batch:

  | Per meeting in a verify pass | Bytes read | Arithmetic | Per byte |
  |---|---|---|---|
  | Attention over its KV cache (37k tokens × 112 KB) | 4.2 GB | 8 checked tokens × 2 query heads per cached head | 16 |
  | Its share of the weight multiplies (8 tokens × 1.19 GFLOP) | (shared 1.2 GB) | 9.5 GFLOP | 2.2 |
  | **Total** | | | **about 18** |

  An H200 becomes compute-bound at about 206 operations per byte (989 TFLOPS over 4.8 TB/s). Each added meeting brings its own bytes and its own arithmetic in the same ratio, so the pass stays about 11 times short of that point at 20 meetings or at 2,000. Only the shared weights raise the ratio with the batch, and on meetings they are 1.2 GB against 4.2 GB of cache per meeting. Per request, once the shared weights are spread over enough requests to ignore, the ratio is 16 + 9.5 GFLOP / (112 KB × context length), which reaches 206 only below about 440 tokens of context. That takes nearly empty contexts and a decoder whose weights outweigh its cache. Qwen3-ASR has both (about 90 tokens per clip on a 3.4 GB decoder), and its verify pass starts to cost real compute past 32 requests. MOSS-TD's short clips do not: at about 360 tokens of context per request, the same calculation puts the crossover past about 150 requests even at peak rate. Measured on one H200 with the 800 movies800 clips, the gain falls from about 1.7x at one request to 1.3–1.4x from 32 to 512 and is still 1.25x with all 800 clips in flight at once. On MOSS-TD's small decoder, the KV cache stays in charge even on short clips.

**MoE targets hold up better (likely, not profiled).** With one request, verifying a block of tokens activates more experts than one token does, so verifying is not free even at one request. Under load, the baseline is already reading most experts. That would explain why Qwen3-Omni's transcription gain stays flat under load and its chat gain rises from 1.12x to 1.54x.

## Training: How Close the Draft Gets

This work started from Yuekai Zhang's [SpeechSpec](https://github.com/yuekaizhang/SpeechSpec), which trained the first speech drafts we served: DFlash and EAGLE-3 drafts for Qwen3-Omni's thinker and a DSpark draft for CosyVoice3. With his guidance we changed how the drafts are trained, and the drafts below beat those earlier ones: Qwen3-Omni transcription 1.86x against 1.63x, chat 1.12x against 1.01x, and CosyVoice3 1.41x against 1.15x in English and 1.54x against 1.47x in Chinese, all at one request. We thank him for the drafts, the training code and his advice throughout.

Two training recipes covered every draft that worked.

### Self-Labelled Drafts for ASR-Style Decoders

Qwen3-ASR (0.6B and 1.7B), Fun-ASR-Nano, ARK-ASR-3B, MOSS-Transcribe-Diarize and Ming-3.0-audio-flash.

- **The recipe:** label 0.9–1.7k hours of licensed audio with the target's own greedy transcripts. Cache the audio embeddings once and train a 5-layer draft on the decoder alone, with a 48k-token vocabulary.
- **Results:** accept 3.8–5.4 at block 8 (Ming-3 7.1 at block 16) on 2–19 languages. Against published drafts: Qwen3-ASR 5.4 vs 3.5 (5.6 vs 2.8 on long audio), ARK-ASR 3.8 vs 1.2.
- **Long audio needs its own phase.** Drafts trained only on short clips collapsed past 30 s, to about 1.4 accepted tokens. A second phase on 30–240 s spans fixed it; MOSS-TD trained on files up to 90 minutes.

**Accept length by language.** English and Chinese accept the most on most drafts. The widest spread is ARK-ASR's: 6.1 on English and 2.9–4.0 on its other 17 languages besides Chinese.

<div align="center">
  <img src="images/spec-decode-accept-by-language.svg" alt="Offline accept length by language for each ASR draft: Ming-3.0-audio-flash 7.10 overall, Qwen3-ASR-1.7B 5.43, Qwen3-ASR-0.6B 5.19, MOSS-Transcribe-Diarize 4.99, Whisper distil draft 5.53, Fun-ASR-Nano 4.59, ARK-ASR-3B 3.78, Whisper DFlash 3.33" width="90%">
</div>

*Each draft's held-out evaluation in its training notes and model card; offline greedy simulation of accepted tokens per round. Every draft proposes at most 7 tokens per round except Ming-3's, which proposes 15 (block 16), so its 7.10 is not comparable with the rest.*

### Fine-Tuned Drafts for Omni Thinkers

Qwen3-Omni-30B-A3B and MiniCPM-o 4.5.

- **The recipe:** start from a public DFlash draft for the base LLM and fine-tune it on 165–170k of the thinker's own answers to text, image and audio prompts.
- **A second stage fixes a weak workload** without hurting the rest: Qwen3-Omni GSM8K went from 407 to 449 tokens per second.
- **Results:** Qwen3-Omni transcription 1.86x (SpeechSpec's DFlash draft 1.63x), chat 1.12x at one request and 1.54x at 16. MiniCPM-o chat 2.01x and speech output +35%, tied with the existing draft but under a clean license. Accuracy unchanged on all CI sets.

### DFlash2: More Accepted Tokens Are Not Always Faster

DFlash2 keeps DFlash's one-pass draft and adds a learned selector that picks the guesses from each position's top candidates, over the target's full vocabulary. We retrained two drafts with it, each warm-started from our DFlash draft on the same data.

- **MOSS-TD:** offline accept rose from 4.99 to 5.57 (+12%). Served on one H200 it is up to 5% faster than the DFlash draft on short clips and 3–8% faster on long meetings, with the same accuracy. It ships as an opt-in second draft.
- **Qwen3-ASR-1.7B:** offline accept rose from 5.43 to 5.70 (+5%), and served accept by 3–7%, but throughput stayed within noise to 5% lower. The DFlash2 draft reads 1.17 GB per round against 0.73 GB for the DFlash draft, mostly its full-vocabulary output head, so a round reads 11% more and takes 5–8% longer, which cancels the gain. Even on long audio, accept rose 4%, and speed was the same at one request and 5% lower at four.

The rule from Question 5 applies to the draft itself: a higher accept length pays only where it outgrows the extra cost per round, which is easiest on long, decode-heavy requests.

### Lessons That Held Across Models

1. **Label through the served path.** The server feeds the decoder something different from the reference processor (Fun-ASR keeps an eighth of the audio frames), and prompts differ too. Check that the target's top choice on the rebuilt input matches the served token (97.9–99.6%) before training.
2. **A warm start beats training from scratch,** even when the base-LLM draft accepts about 1.0 on the thinker: 4.08 vs 3.49 on MiniCPM-o.
3. **More data beats more epochs** once held-out accept stops rising while training accept still climbs.
4. **Smaller results:** a 32k-token vocabulary was always 0.06–0.19 below 48k. Speech-output prompts for MiniCPM-o could not be labelled through the HTTP API, so speech output gained less than chat.

## From Drafts to Defaults

A draft that wins a benchmark is not yet a default. A model turns its draft on by default only when the draft passes five gates, tracked per model in the [speculative decoding roadmap](https://github.com/sgl-project/sglang-omni/issues/2941):

| Gate | Passes when |
|---|---|
| Gain | Faster than no draft at one request, by more than the gap between two runs of the same server |
| Accuracy | The model's CI accuracy checks pass with the draft on |
| Not worse | From 1 to 16 concurrent requests: at least 0.97x throughput, p95 latency no more than 5% higher, and first output no more than 5% or 5 ms later, whichever is larger |
| No new failures | Every request a server without the draft accepts also succeeds with it |
| Guarded | The model's CI runs with the draft on, so a regression shows up there; a model without a CI stage needs none added |

Every model in the table at the top passes. MiniCPM-o was gated on one H100; on one H200 its text answers to MMSU's spoken questions at 16 requests start 24 ms later at the 95th percentile (+6.9%), just past the bound, while throughput is still 1.06x. Ming-3.0-audio-flash passes with limits: its thinker keeps recurrent state for every drafted token (Question 5), so MTP goes on by default only up to 32 running requests (64 leaves no room for the KV cache on two H200s), and our faster block-16 DFlash draft (1.6x on transcription) stays opt-in because it is slower than no draft on audio questions (0.71–0.79x on MMSU), though since #4220 it fits 32 running requests. Nemotron-3.5-Transcribe has the same kind of state, an fp32 copy per drafted token of every slot (11.7 GB at 64 slots), so its MTP layer goes on by default only on GPUs with at least 128 GiB; on an 80 GB GPU the default server would not start.

Two drafts stay opt-in. What holds each back comes from the five questions above, not from low acceptance:

- **Whisper large-v3** (distil draft, 1.68x at one request on an H100 with 7 draft steps) fails Not worse on time to first text: on Chinese clips it comes 5.5 ms later at one request, where the bound is 5 ms, and 12–52 ms later from 2 to 16 requests. Its draft is a whole second model, so a round takes several plain steps (about four at 16 requests). A request that arrives during a round waits for it before its prefill, waits again for a prefill slot, pays for the draft's own prefill (2.5 ms), and, when its prefill token is not text, waits one more round for its first text. Fewer draft steps shorten the round but lose the gain first: 1 step is 0.86x. Passing would take a prefill that runs inside a round. For batch or non-streamed transcription it is still the better setting: 1.3–1.7x, lower full-request latency at every load, identical text.
- **Qwen3-Omni's thinker** is 1.9x faster on transcription and 1.6–1.8x on MMMU with our draft, which keeps the thinker's full 65,536-token context. MMSU's answers are about one token long (it accepts 1.11 per round), so there is nothing to save there and the draft's cost shows: 0.90x at one request and 0.94x at eight (Question 4). With speech output the talker sets the pace, and first audio on open answers comes later from 4 requests. A draft that steps aside on few-token answers would fix both (What's Next).

## What's Next

What remains is coverage (inputs, decoding modes and hardware the drafts have not been tested on) and a few draft designs that could accept more per round or cost less.

- **Coverage gaps in training:**
  - Speech-output prompts for MiniCPM-o.
  - Sampled decoding, not only greedy.
  - Quantized targets and Apple Silicon, where accept has not been measured.
  - Fun-ASR fed all its audio frames, as other runtimes do.
- **Better drafts to try:**
  - Bigger blocks where verifying is cheap. On Ming-3, block 16 with 8 draft layers reached 7.1 accepted tokens against 5.3 at block 8. MOSS-TD meetings are the next candidate: their verify pass reads each cache once, whether it checks 8 tokens or 16.
  - A draft that reads less of a long context. The MOSS-TD draft attends over the whole meeting, and reading its cache is about 2.5 ms of its 3.3 ms pass at 16 meetings. A draft trained to attend only to recent positions, relying on the target's hidden states for the audio, would read a fraction of that, if acceptance holds.
  - Soft labels, for the sampled-decoding gap above. Every draft so far learned the target's greedy output; training on the target's full next-token distribution should keep acceptance up when the server samples.
  - Adaptive draft length. Few-token answers lose on every draft we tried; a draft that sends fewer guesses, or none, when its confidence is low would keep the gain on long answers without the loss on short ones. Open-ended prose needs it too: the Qwen3-Omni draft, never trained on images or video, accepts 2.0 on image and video descriptions, as on open-ended text chat (1.9-2.4), right at its break-even of about 2.1 at one request, so training on visual prompts would not help.
  - A cheaper DFlash2 round: an fp8 output head, or a vocabulary cut to what the traffic uses, could keep the selector's accept gain without the extra read.
- **Whisper:** a DFlash-style draft that reads the encoder output, to get distil-level accept from a cheaper draft.
- **TTS:** stop pursuing lossless drafts on multi-codebook models. Speculation still fits TTS models with one token stream, like CosyVoice3.

## Appendix

### A.1 The Drafts

Our drafts are public on Hugging Face under Apache-2.0 (Ming-3: MIT, like its target).

| Target | Draft | Languages | Trained on |
|---|---|---|---|
| Qwen3-ASR-0.6B | [Qwen3-ASR-0.6B-dflash](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-0.6B-dflash) | en, zh, ja | 1,600 h |
| Qwen3-ASR-1.7B | [Qwen3-ASR-1.7B-dflash](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-1.7B-dflash) | en, zh, ja | 1,600 h |
| Qwen3-ASR-1.7B | [Qwen3-ASR-1.7B-dflash2](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-1.7B-dflash2) (DFlash2) | en, zh, ja | 1,600 h |
| MOSS-Transcribe-Diarize | [MOSS-Transcribe-Diarize-dflash](https://huggingface.co/wilsonzheng0327/MOSS-Transcribe-Diarize-dflash) | 8 | 1,309 h, files up to 90 min |
| MOSS-Transcribe-Diarize | [MOSS-Transcribe-Diarize-dflash2](https://huggingface.co/wilsonzheng0327/MOSS-Transcribe-Diarize-dflash2) (DFlash2) | 8 | 1,309 h, files up to 90 min |
| Fun-ASR-Nano | [Fun-ASR-Nano-dflash](https://huggingface.co/wilsonzheng0327/Fun-ASR-Nano-dflash) | en, zh, ja, yue | 1,700 h |
| ARK-ASR-3B | [ARK-ASR-3B-dflash](https://huggingface.co/wilsonzheng0327/ARK-ASR-3B-dflash) | 19 | 1,065 h |
| Ming-3.0-audio-flash | [Ming-3.0-audio-flash-dflash](https://huggingface.co/wilsonzheng0327/Ming-3.0-audio-flash-dflash) | en, zh | 893 h |
| Whisper large-v3 | [Whisper-large-v3-distil-draft](https://huggingface.co/wilsonzheng0327/Whisper-large-v3-distil-draft) | en, zh, ja, yue | 2,740 h |
| Qwen3-Omni-30B-A3B thinker | [Qwen3-Omni-30B-A3B-Instruct-thinker-dflash](https://huggingface.co/wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash) | en, zh | 170k prompts |
| MiniCPM-o 4.5 thinker | [MiniCPM-o-4_5-thinker-dflash](https://huggingface.co/wilsonzheng0327/MiniCPM-o-4_5-thinker-dflash) | en, zh | 166k prompts |
| Fun-CosyVoice3-0.5B | [Fun-CosyVoice3-0.5B-2512-dspark](https://huggingface.co/wilsonzheng0327/Fun-CosyVoice3-0.5B-2512-dspark) (DSpark) | en, zh | LibriTTS-R, AISHELL-1 and Common Voice texts, and YODAS2 captions |

Each draft's model card has its data sources, settings and full evaluation tables.

### A.2 How Frames (or Tokens) per Round Are Counted

A round keeps drafted items only up to the first one the target rejects, and the target always adds one item of its own. So a round yields 1, plus the chance the first drafted item passes, plus the chance the first two both pass, and so on. Every accept length and frames-per-round number in this post is counted this way; the simulations do it at every position of real audio, with each drafted item's measured chance of passing.

Worked example: 4 drafted frames per round, each passing 54% of the time.

| Drafted frame | Counts only if | Chance |
|---|---|---|
| 1st | it passes | 0.54 |
| 2nd | the 1st and 2nd pass | 0.54 × 0.54 = 0.29 |
| 3rd | the first three pass | 0.16 |
| 4th | all four pass | 0.09 |
| Total | drafted frames kept per round | 1.07 (from the unrounded rows; the rounded ones add to 1.08) |

With the frame the target always makes, that is about 2.07 frames per round. The chain is why the rate per frame must be high before a round gains much: at 5.5% per frame the sum barely moves past 1.

### A.3 Why a Perfect Draft Gets 4.94–4.96, Not 5

The TTS simulations score a round that starts at every frame of real audio, and a drafted frame that would fall past the end of its utterance counts as rejected. A perfect draft keeps all 4 drafted frames everywhere except the last three starting points of each utterance:

| Frames left after the round starts | Frames a perfect draft keeps | Frames per round | Short of 5 by |
|---|---|---|---|
| 4 or more | 4 | 5 | 0 |
| 3 | 3 | 4 | 1 |
| 2 | 2 | 3 | 2 |
| 1 | 1 | 2 | 3 |

An utterance therefore loses 6 frames in total, spread over every round that starts in it. On an utterance of 100–150 frames that is 0.04–0.06 per round, which matches the 4.94–4.96 measured. The gap is a property of the measurement, not of the draft.

### A.4 Reading Entropy and KL Divergence in Nats

**Entropy** measures how spread out the target's choice of code is. Raising e to the entropy gives the number of equally likely codes with the same spread:

| Entropy (nats) | Same spread as a uniform pick among | Where it shows up |
|---|---|---|
| 2.0 | 7 codes | Low end of the four other TTS models |
| 2.58 | 13 codes | Zonos3's semantic codebook |
| 3.0 | 20 codes | Zonos3's acoustic codebooks, low end |
| 3.5 | 33 codes | Zonos3's acoustic codebooks, high end |

**KL divergence** measures how far the draft's distribution is from the target's, also in nats. A drafted code is accepted with probability equal to the overlap of the two distributions, and Pinsker's inequality puts a floor under that overlap: at least 26% at 1.09 nats of KL, Zonos3's lowest codebook, and only about 2% at 1.93 nats, its highest. Zonos3's measured overlap per code, 39–56%, sits above that floor but far below the 94% that 2 frames per round would need; Pinsker guarantees 94% only below about 0.007 nats.

### A.5 Per-Request Timelines

The charts below follow one request from the moment the client sends it (0 ms) to its last word, without and with the draft. A probe tagged every GPU pass with the requests it served: filled blocks are this request's own work, outlines are passes that served only other requests.

<div align="center">
  <img src="images/spec-decode-qwen3-asr-request.svg" alt="One Qwen3-ASR clip from send to last word: alone, the draft finishes at 25.6 ms against 42 ms; among 16 requests, the clip waits about 60 ms for its prefill and finishes at 94.8 ms against 116.5 ms" width="90%">
</div>

*The draft makes decoding 2.3–2.5x faster, but at 16 requests the clip first waits about 60 ms for its prefill. Probe on SGLang Omni main, one H200: SeedTTS English clips, each sent once. The clip shown is the one nearest the median latency and prefill start on both servers; the table gives medians over 64 clips at 1 request and about 275 at 16.*

| Qwen3-ASR, medians in ms | 1 request, no draft | 1 request, draft | 16 requests, no draft | 16 requests, draft |
|---|---:|---:|---:|---:|
| Audio encoder starts | 5.7 | 5.4 | 17.5 | 31.2 |
| Audio encoder takes | 2.6 | 2.6 | 7.9 | 7.7 |
| Prefill starts | 9.5 | 9.4 | 57.0 | 67.1 |
| Prefill takes (about 75 tokens in one pass) | 3.6 | 3.7 | 7.7 | 8.7 |
| First text arrives | 14.2 | 16.4 | 69.6 | 82.8 |
| Decoding takes | 27.8 | 12.3 | 50.9 | 20.0 |
| Done | 40.8 | 25.2 | 115.0 | 97.4 |
| Decode passes | 17 steps | 4 rounds | 15 steps | 3 rounds |
| GPU time of one target pass | 1.6 | 2.1 | 2.3 | 2.4 |
| Wall time of one step or round | 1.6 | 3.2 | 3.4 | 5.7 |

At 1 request the draft changes only decoding. Everything before it takes the same 13 ms on both servers, decoding falls from 28 to 12 ms, and the clip is done 1.7x sooner. At 16 requests the draft still cuts decoding 2.5x, from 51 to 20 ms, but the clip's prefill starts 57–67 ms after it was sent. Prefills run in bursts, about 8 clips at a time without the draft and 10 with it, while the running batch keeps decoding. The draft does not shorten that wait and lengthens it a little. So the clip is done only about 1.2x sooner.

Phase times are the mean of two probed runs, which agree within 1 ms at 1 request and 7 ms at 16. The probe slows the draft server by about 10 ms per request at 16 requests, so the end-to-end gains come from a third run without it (done at 41.4 and 24.4 ms at 1 request, 112.3 and 88.0 ms at 16).

<div align="center">
  <img src="images/spec-decode-moss-td-request.svg" alt="One MOSS-TD meeting from send to last word: alone, done at 12.8 s with the draft against 30.3 s; among 16 meetings, done at 66.7 s against 228.1 s" width="90%">
</div>

*A meeting is nearly all decoding, and the draft cuts decoding 2.7x alone and 3.8x among 16. Same probe and day: AISHELL-4 meetings. Alone: the one meeting sent; among 16: the meeting nearest the median latency on both servers. The table gives that one meeting alone and medians over the 16.*

| MOSS-TD, in seconds unless marked ms | 1 meeting, no draft | 1 meeting, draft | 16 meetings, no draft | 16 meetings, draft |
|---|---:|---:|---:|---:|
| Audio encoder starts | 1.76 | 1.77 | 5.42 | 4.77 |
| Audio encoder takes | 0.30 | 0.30 | 0.69 | 0.58 |
| Prefill starts | 2.07 | 2.08 | 7.61 | 8.19 |
| Prefill takes (30k tokens in 8–9 chunks) | 0.33 | 0.39 | 0.40 | 0.32 |
| First text arrives | 2.39 | 2.46 | 8.34 | 8.50 |
| Decoding takes | 28.0 | 10.3 | 218.0 | 57.2 |
| Done | 30.3 | 12.8 | 224.2 | 65.9 |
| Decode passes | 12,756 steps | 2,384 rounds | 13,083 steps | 2,607 rounds |
| GPU time of one target pass, ms | 2.1 | 2.5 | 16.4 | 16.0 |
| Wall time of one step or round, ms | 2.2 | 4.3 | 16.6 | 22.1 |

Meetings behave differently. The first text arrives after 2.4 s alone and 8.4 s among 16, about the same on both servers, and everything after that is decoding. The draft makes decoding 2.7x faster alone and 3.8x faster among 16, and because decoding is more than 90% of a meeting, the meeting is done 2.4x and 3.4x sooner.

### A.6 From Bytes Read to Speedup

The round-cost and memory-read charts in [What a Round Costs](#what-a-round-costs), as numbers. Each arrow goes from one request at a time (c=1) to 16 at once (c=16). Bold numbers are the ones used in the speedup calculation.

| c=1 → c=16 | Qwen3-ASR, short clips | MOSS-TD, meetings |
|---|---|---|
| 1. KV cache per request | About 90 tokens × 112 KB = **10 MB** | About 37k tokens × 112 KB = **4.2 GB** |
| 2. A plain step reads, at c=16 | 3.4 GB of weights, shared by the batch, + 16 × 10 MB = **3.6 GB** | 1.2 GB of weights + 16 × 4.2 GB = **68 GB**, one cache per request |
| 3. Plain step time | **1.52 → 1.76 ms**: barely grows; at most 0.75 ms is reading | **2.06 → 16.31 ms**: grows with each meeting; at least 14 ms is reading |
| 4. A draft round reads | **1.2x** a step: verify reads what a step reads, plus the draft model | **1.2x** a step: verify reads each cache once for all 8 tokens, plus a draft cache a sixth the size |
| 5. Draft round time = verify + draft + rest | 2.07 + 0.56 + 0.44 = **3.07 ms** → 2.41 + 0.81 + 2.29 = **5.51 ms**; it grows mostly in the rest (host work), not in reading | 2.54 + 0.81 + 0.69 = **4.04 ms** → 16.32 + 3.30 + 1.12 = **20.74 ms**; it grows mostly in reading |
| 6. Round in plain steps = row 5 ÷ row 3 | 3.07 ÷ 1.52 = **2.02** → 5.51 ÷ 1.76 = **3.13** | 4.04 ÷ 2.06 = **1.96** → 20.74 ÷ 16.31 = **1.27** |
| 7. Tokens per round | **4.47 → 4.48** | **5.14 → 5.23** |
| 8. Decoding speedup = row 7 ÷ row 6 | 4.47 ÷ 2.02 = **2.2x** → 4.48 ÷ 3.13 = **1.4x** | 5.14 ÷ 1.96 = **2.6x** → 5.23 ÷ 1.27 = **4.1x** |
| 9. End to end: time left = share not decoding + decoding share ÷ row 8 (shares without the draft, Question 4) | c=1: 30% + 70% ÷ 2.2 = 62% → **1.6x** (measured 1.67x); c=16: 62% (the non-decoding share) + 38% ÷ 1.4 = 89% → **1.1x** (measured 1.14x) | c=1: 7% + 93% ÷ 2.6 = 43% → **2.3x** (measured 2.39x); c=16: 2% + 98% ÷ 4.1 = 26% → **3.8x** (measured 3.52x in the November run, whose 16 meetings all start together, so the batch thins out as they finish; the December 3 run keeps 16 slots full with 40 requests and measures 3.85x) |
| Hence | More clips add work the draft cannot save, so the gain falls | More meetings add reading the draft does save, so the gain rises |

### A.7 Glossary

- **Token:** the small unit a model reads and writes, such as a word piece of text or one audio code.
- **ASR / TTS:** automatic speech recognition (audio in, text out) and text to speech (text in, audio out).
- **Target:** the full model whose output we want faster. **Draft:** the small, cheap model that guesses the target's next tokens.
- **Round:** one draft-and-check cycle. **Block:** the tokens a round checks, the last kept token plus the guesses (7 guesses in a block of 8).
- **Accept length:** the average number of tokens a round keeps, counting the target's own token. Higher is better.
- **Plain (decode) step:** one ordinary decode step without a draft, producing one token.
- **Prefill:** the first pass, which processes the whole prompt (or audio) before the first token is written.
- **KV cache:** the stored attention keys and values for every earlier token, so each new step does not recompute them.
- **Request, batch:** a request is one clip to transcribe or one text to speak; a batch is the requests the server works on together.
- **Greedy decoding:** always taking the model's single most likely next token. **Sampling:** picking among likely tokens at random, shaped by settings such as temperature and top-k.
- **Audio code, codebook, frame:** a codec compresses audio into discrete audio codes. Many codecs describe each short slice of audio with several codes at once, one from each of several codebooks (tables of possible code values). That bundle is a frame, and it is what many TTS models emit per step.
- **Lossless:** the output is identical to decoding without a draft (under greedy decoding) or follows the same distribution (under sampling).
- **Break even:** the point where a draft saves exactly as much time as it costs. Above it drafting helps; below it drafting slows things down.

## Usage

On CUDA, a model whose draft is on by default needs no extra flags. For example, Qwen3-ASR-1.7B loads its pinned DFlash draft:

```bash
sgl-omni serve --model-path Qwen/Qwen3-ASR-1.7B --port 8000
```

To serve without the draft, set `disable_speculative_decoding` on the stage that runs it (`asr` here; `thinker` or `tts_engine` on other models):

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-ASR-1.7B \
  --asr.engine.disable_speculative_decoding true \
  --port 8000
```

A default draft is added only on CUDA, only to a stage that does not set another speculative algorithm, and only within the limits its entry in the draft registry sets: `tp_size` 1 for most models, up to 4 and 32 running requests for Ming-3.0-audio-flash, and GPUs of at least 128 GiB for Nemotron-3.5-Transcribe. Each model's cookbook in the [SGLang Omni docs](https://github.com/sgl-project/sglang-omni/tree/main/docs/cookbook) gives the commands for its opt-in drafts, such as MOSS-TD's DFlash2 draft, Whisper's distil draft and our Qwen3-Omni thinker draft, and the measured results behind them.

## Acknowledgments

We thank Yuekai Zhang. His SpeechSpec drafts were the first we served, and his guidance shaped the training recipes in this post. We also thank Qun1023 and wirybeaver, whose DSpark drafts for MiniCPM-o and Ming-3.0-asr-tiny now serve by default.
