# Dictation Is Not Transcription: Every Experiment Behind Voxt's In-Speech Recognition and Revision

[Voxt](https://github.com/sgl-project/sglang-omni/tree/main/Voxt) is an open-source dictation app for macOS built on [SGLang Omni](https://github.com/sgl-project/sglang-omni). Press a shortcut to start speaking, press it again to stop, and the text appears at the cursor.

Two models work in series. A speech recognition model turns the audio into a transcript, and a large language model (LLM) revises the transcript into text that is ready to send. After the recording stops, each model in turn has to work through the whole thing, so the longer the recording, the longer the wait.

Today on an M5 Max, the median wait after stop is 0.13 seconds with speech recognition alone, and 0.32 seconds at best with LLM revision added.

This post records the experiments we ran to shorten that wait, in the order we tried them. It is written to be easy to follow, and each concept is explained where it first appears. The post is long, so you may want to read the TL;DR below first and then pick sections from the table of contents.

For how speculative decoding works and how the draft model was trained, see the [companion post](../speculative-decoding/spec-decode-speech.md).

## TL;DR

- **Voxt moves the work after stop into the time the user is speaking.** Recognition and revision are already running while the user talks. After stop, Voxt only has to check the results it already has and process the last short stretch.
- **Recognition: the wait after stop fell from 1.5 s to 0.23 s.** These are medians on an M4. The largest saving came from reusing what the live preview had already computed.
- **Revision: most of the time goes to generation.** Generating the output ahead of time at pauses cut the median wait from 688 ms to 358 ms, with no measurable change in score.
- **Long dictations: revise piece by piece in one conversation.** For a 40-minute dictation, the wait after stop fell from 52.55 s to 0.38 s.
- **Prompt and model.** Naming fillers, repetitions, self-corrections and number formats in the prompt raised Haiku 5.5 by 5.9 points. The highest-scoring model was Gemma 4 31B with reasoning off.
- **End to end.** Averaged over three LLM judges, Voxt with Gemma 4 31B scored 88.04 with a 0.60 s wait after stop. Against other dictation apps, Voxt's configurations were better on both quality and latency.

## Contents

1. [The problem: dictation needs revision, and revision takes time](#1-the-problem-dictation-needs-revision-and-revision-takes-time)
2. [Where the time goes: the original serial flow](#2-where-the-time-goes-the-original-serial-flow)
3. [How we measured](#3-how-we-measured)
4. [Part one: speech recognition on Apple Silicon](#4-part-one-speech-recognition-on-apple-silicon)
5. [Part two: revising with an LLM](#5-part-two-revising-with-an-llm)
6. [End to end: Voxt against other products](#6-end-to-end-voxt-against-other-products)
7. [Looking back](#7-looking-back)
8. [Code, data and reproduction](#8-code-data-and-reproduction)

## 1. The problem: dictation needs revision, and revision takes time

People do not speak the way they write. Say a user tells the microphone “Move the review to Tuesday, sorry, Thursday.” A speech recognition model writes down both days as spoken, while the user only wants to send “Move the review to Thursday.” The same goes for fillers such as “um” and “you know,” words said twice, and half sentences abandoned and started over. Transcription asks what the user said; dictation asks what the user meant to write. We call the text the user meant to write the **target text**.

<p align="center">
  <img src="images/voxt-ui-a.png" alt="Voxt's dictation overlay showing the live transcript, and the revised sentence inserted at the cursor with the self-correction removed" width="80%">
</p>

*While you speak, the overlay shows a live transcript. When the dictation ends, Voxt inserts the text at the cursor with the self-correction removed.*

Getting from the transcript to the target text takes one more editing step. We call it **revision** and hand it to an LLM. That adds one model inference on top of automatic speech recognition (ASR). The obvious way to do it is to wait for the user to stop, let the recognition model produce a transcript, and then send the transcript to the LLM. The longer the recording, the slower both steps become, and the longer the user waits.

So we set three requirements for a dictation app, and the trade-offs later in this post are judged against them.

- **R1, latency.** Text should be inserted soon after stop, and the delay should stay low for long recordings too.
- **R2, intent.** Fillers and the wording before a self-correction should go, and the right numbers and names should stay. Where nothing needs changing, the wording and order stay as spoken.
- **R3, privacy.** Users can choose a cloud API, or keep both audio and transcript on the machine.

### What existing products do

Several products already work on the same problem. The table below lists how a few of them go about it.

| | Voxt | Open-source app A | Commercial product B | Commercial product C |
|---|:---:|:---:|:---:|:---:|
| Open source | Yes | Yes | No | No |
| Local ASR and LLM | Yes | Yes | No | No |
| Remote LLM of the user's choice | Yes | Yes | No | No |
| Local ASR in a separate server process | Yes | No | No | No |
| Revision while speaking | Yes (remote LLM) | No | Not disclosed | Not disclosed |

*Features are taken from each product's documentation and public source code. Product B shows no live transcript, and its published time budget from stop to inserted text is 700 ms. Product C states that dictation is processed in the cloud.*

There is related research as well. Streaming recognition spreads transcription over the recording, which leaves less audio to process after stop. Removing disfluencies and repetitions, restoring punctuation and writing spoken numbers as digits are edits an LLM can make in one pass. AgenticASR revises transcripts with an LLM and introduced AASR-Bench, which we use to score the finished text. Other systems generate revised text straight from audio, such as FormalASR for formal Chinese, and audio language models that follow spoken instructions.

## 2. Where the time goes: the original serial flow

The original flow was serial. After the user pressed stop, the recognition model processed the whole recording and produced a transcript, the LLM revised it, and the result was inserted at the cursor. This section breaks that wait down. The optimizations in the two parts that follow each target one of the costs described here.

<p align="center">
  <img src="images/voxt-serial.svg" alt="The original serial flow. While the user speaks, the app only records. After stop, the recognition model encodes, prefills and decodes the whole recording; the LLM then reads the full transcript and generates the revised text; finally the text is inserted at the cursor. Recognition and revision both take time in proportion to the length of the recording." width="90%">
</p>

*The original serial flow. After stop, recognition and then revision each process the whole recording, and both take time in proportion to its length.*

The user's wait is the two blocks after stop in the figure: recognition first, then revision, each done by one model.

### Recognition and revision are separate stages

Voxt has a separate interface for each, and users choose independently where each step runs.

- **Voxt can recognize speech on the Mac or call a remote speech service.** Locally it can use SGLang Omni's native runtime, which supports more than ten models including Qwen3-ASR, MOSS-Transcribe-Diarize and Whisper, or the dictation built into macOS.
- **Voxt can send revision requests to a local model or a cloud API.** Both can use an OpenAI-compatible interface, and Anthropic can also go through the Messages API. With local recognition and remote revision, only the transcript is sent to the provider.

---

### What recognition costs

Qwen3-ASR is built much like a typical multimodal LLM, with an audio encoder in front and an autoregressive decoder behind it. A request goes through three steps, and the “recognition” block in the figure is drawn as those three.

- **Encode** turns sound into a sequence of vectors. The audio is converted to log-mel features and fed to the encoder in 8-second windows.
- **Prefill** is the decoder reading the whole input in one go and producing the first token. The input is those audio vectors plus a short prompt, about 14 tokens per second of audio.
- **Decode** generates the text token by token, and each token takes one full run of the decoder.

The work in all three steps grows with the length of the recording, and so does the wait. On an M4 with 150 utterances, the median wait from stop to the final transcript was 1,502 ms and the P95 was 3,377 ms. The wait is almost proportional to the recording length: about 0.67 s for a recording of around 6 seconds and 3.80 s for one of around 35 seconds, or roughly 109 ms more for each extra second of speech.

The last step costs the most: for every token it generates, the decoder reads its weights from memory once. With the 6-bit 1.7B model that is about 1.40 GB per step, and the peak read bandwidth we measured on the M4 is about 98.2 GB/s, so one pass over the weights takes at least 14.3 ms.

One more case makes prefill more expensive. If the user has set up a dictionary, its terms go into the recognition request as hints, and the decoder has more input to read. With 463 terms in the dictionary, each dictation waits about 2.3 seconds longer.

### What revision costs

Revision is one LLM request, and its wait has two parts: waiting for the first token, then waiting for the rest to be generated one by one. For a short dictation, more than half the wait goes to the first token: revising short dictations with Claude Haiku 5.5, the median time to first token was 548 ms out of about 900 ms in total. For a long dictation, almost all of the wait is generation: for a 40-minute dictation on a self-hosted DeepSeek V4.1 Flash, the median wait was 52.55 s, of which the first token took only 0.38 s.

---

Adding the two medians together roughly, a dictation of ordinary length waited more than two seconds after stop, and both steps grow with the recording. This is where we started.

## 3. How we measured

We use AASR-Bench as the benchmark. It has 917 Mandarin and English utterances, each with a target text and a set of rubric questions. The rubric covers four things: whether the content is kept, whether spoken clutter is removed (we use *filter* for fillers, repetitions and self-corrections), whether formatting such as numbers and punctuation is right, and whether the rephrasing is appropriate. An LLM judge scores the output against the rubric, out of 100. A verbatim transcript usually scores only about 40–47, so however accurate the recognition is, unrevised text stays in the forties.

Formal comparisons use 150 held-out utterances (the test set). Early tuning used another 150 utterances (the development set), and the prompt experiments used one more sample of 150 (set C). Long dictations are built by joining short recordings from the benchmark and keep their original rubric questions.

The post uses three kinds of wait. All start at stop and differ in where they end:

- **Insertion latency**: until the last time text is written into the text field. The product comparison uses this.
- **Wait for the final transcript**: until the recognition model delivers the final transcript. The recognition experiments use this.
- **Wait for the revised text**: until the last revision token arrives, including whatever recognition time remains. The revision replays use this.

For the product comparison, three judge models score independently and we report the mean; day-to-day iteration uses Claude Sonnet 5.5 or Haiku 5.5. Revising the same input twice gives scores that vary, so we treat differences under about 3 points as noise. A $`\pm`$ or a range in parentheses after a score difference is the 95% interval of the paired difference. Recognition error is word error rate (WER) for English and character error rate (CER) for Mandarin.

## 4. Part one: speech recognition on Apple Silicon

After the recording stops, the recognition model has to deliver a final transcript that replaces the live preview the user saw while speaking. This part describes how we shortened the wait for that pass, step by step.

The sections follow the order we tried things in: first moving recognition into its own C++ process, then adding speculative decoding to the decoder, then optimizing GPU kernels, and finally reusing the computation already done while the user was speaking. Most of the results in 4.4 never reached the main branch, because recognition was already fast enough without them; they are kept here as a record of the experiments.

### 4.1 The cumulative changes to recognition

The table below shows the result as the changes accumulate, measured on one M4 with the 8-bit Qwen3-ASR-1.7B model. Each row adds one change to the row above.

| Runtime (cumulative) | PR | Median | P95 | Long recordings (24, 44–118 s) | Extra wait from 463 dictionary terms |
|---|---|---:|---:|---:|---:|
| Plain decoding | before #4181 | 1,502 | 3,377 | 2,757 | 2,333 |
| + speculative decoding (DFlash) | #3285 | 915 | 1,950 | 1,316 | 2,369 |
| + faster kernels (native kernel stack) | #4181–#4190 | 770 | 1,457 | 949 | 2,313 |
| + preview reuse | #4589 | 354 | 1,023 | 944 | 472 |
| + piece reuse | #4593 | 341 | 913 | 623 | 165 |
| + background decoding | #4747, #5072 | **226** | **365** | **234** | **53** |
| Reduction | | −85% | −89% | −92% | −98% |

*Waits are in milliseconds. Unless a column says otherwise, the data comes from the 150 test utterances. The dictionary column was measured on 20 recordings and is the mean extra wait after adding 463 synthetic terms as recognition hints. The last row simulates revision being on without calling a revision model: from #4747 on, with revision enabled the runtime starts finalizing pieces at about 20 seconds into a recording. Recognition in the first five rows is unaffected by the revision switch.*

The accelerated build was faster on all 150 utterances, with a median reduction in wait of 1,262 ms.

The figure below shows how the wait changes with recording length.

<p align="center">
  <img src="images/voxt-runtime-length.svg" alt="Median wait from stop to the final transcript in five bins of recording length from 6 to 35 seconds. Plain decoding grows from 0.67 s to 3.80 s; with speculative decoding, from 0.42 to 1.75; with preview reuse, from 0.24 to 1.12; with background decoding it stays between 0.22 and 0.25 s." width="70%">
</p>

*The median waits by recording length are listed below.*

| Bin (mean length) | n | Plain decoding | + speculative decoding | + kernels | + preview reuse | + piece reuse | + background decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–8 s (6.4 s) | 28 | 668 | 416 | 332 | 240 | 237 | 218 |
| 8–16 s (11.4 s) | 54 | 1,231 | 743 | 594 | 301 | 298 | 216 |
| 16–24 s (19.3 s) | 40 | 2,035 | 1,251 | 931 | 449 | 463 | 248 |
| 24–32 s (27.0 s) | 22 | 2,897 | 1,698 | 1,193 | 801 | 756 | 242 |
| 32–43 s (35.4 s) | 6 | 3,797 | 1,750 | 1,536 | 1,116 | 884 | 252 |
| Slope, ms per extra second of speech | | 109 | 57 | 44 | 26 | 24 | **2** |

The top line in the figure is plain decoding. It reprocesses the whole recording at stop, so in this test each extra second of speech adds about 109 ms of wait. Speculative decoding lowers the cost of generating each token, and the line flattens considerably. With preview reuse and background decoding, most of the recording has been processed before stop, and each extra second of speech adds only 2 ms.

### 4.2 A separate C++ inference process

In Voxt 1.x we used MLX Audio Swift as the ASR inference backend, and Voxt and the model ran in the same process.

The first thing we did was move model inference out of the app and rewrite it in C++ as a standalone service (PR #2577). It is a small inference server: Voxt records, and sends it a request when it needs recognition.

Every step of recognition happens inside this service. It decodes the WAV, extracts log-mel features and tokenizes; then come audio encoding, the decoder, and pipelined greedy decoding.

How much faster is the C++ version? We compared the two on an M5 with 24 GB of memory using 4-bit Qwen3-ASR-0.6B. The table gives the latency of the final pass in milliseconds.

| Audio length | Swift p50 | Native p50 | Swift p95 | Native p95 |
|---|---:|---:|---:|---:|
| Short (128 clips, 2–7 s) | 186 | **107** | 258 | 145 |
| Medium (128 clips, 10–20 s) | 451 | **255** | 1,054 | 355 |
| Long (32 clips, 60–78 s) | 3,282 | **1,147** | 4,545 | 1,426 |

All three groups are much faster, and the gap widens with longer audio. Throughput rose from 22.0 to 51.2 seconds of audio processed per second. On the text side, the native service's output matches the reference Python service, and its error rate is within 0.6 points of Swift's.

<p align="center">
  <img src="images/voxt-runtime-native.svg" alt="Bar chart: with the native C++ service, the median latency of the final pass falls by 42%, 43% and 65% on short, medium and long audio; peak memory falls from 4.24 GB to 2.32 GB, down 45%." width="70%">
</p>

The right half of the figure is peak memory, where the change is just as clear: the peak during the final pass falls from 4.24 GB to 2.32 GB. After each request, the C++ service returns freed MLX buffers to the system, while the Swift version held on to them until the model was unloaded. There is another benefit too: since the runtime is now its own process, Voxt can simply shut it down when it is not needed and get the model's memory back.

### 4.3 Speculative decoding with DFlash

As section 2 said, on Apple Silicon the 1.7B decoder reads its full set of weights from memory for every token it generates, and much of the time goes there. If one pass over the weights costs that much, can one pass confirm several tokens?

That is the idea behind **speculative decoding**. A much smaller **draft model** predicts the next few tokens. The recognition model then takes those candidates as input for one forward pass, which gives the token it would choose at each position, and compares them one by one: every candidate that matches, counting from the first, is accepted; at the first mismatch the recognition model's own choice is used; the candidates after it are discarded. One verification costs about as much as generating one token, since both read the weights once, yet it can confirm several tokens at a time.

In Voxt we implemented it following DFlash, in PR #3285. The figure below shows one round.

<p align="center">
  <img src="images/voxt-dflash.svg" alt="One round of speculative decoding. The draft model reads the recognition model's hidden states and proposes seven candidate tokens at once. The recognition model puts the verified anchor and the seven candidates into one 8-token block and verifies it in a single forward pass: it keeps the longest prefix that matches its own greedy choices, substitutes its own token at the first mismatch, and drops the remaining candidates." width="85%">
</p>

*One round of speculative decoding: the draft model proposes seven candidates, the recognition model verifies them in one pass, keeps the correctly predicted prefix, and adds its own next token.*

The figure has three rows, top to bottom. The first is the text verified so far, whose last token is the anchor for this round. In the second, the draft model reads the hidden states of selected layers of the recognition model and proposes seven tokens at once. In the third, the recognition model forms an 8-token block from the anchor and the seven candidates, verifies it, keeps the longest prefix that matches its own greedy choices, adds the next token it chooses itself, removes the rejected rows from the KV cache, hands the hidden states of the accepted rows back to the draft model, and starts the next round. The service synchronizes with the GPU only once per round and checks each confirmed token against the stop rules.

The draft model for Qwen ASR was trained on the recognition model's outputs for 1,600 hours of English, Mandarin and Japanese recordings. On the evaluation set, an average of 5.4 of its tokens are accepted per round. Training details are in the companion post.

On an Apple M5 with 16 GB we compared plain and speculative decoding on the 392-clip CI corpus. Decoding speeds are below.

| Target model | tokens/s, plain → speculative | RTF, plain → speculative | Tokens per round (of 8) |
|---|---|---|---:|
| 1.7B 8-bit | 57 → **189** (3.3x) | 0.068 → 0.036 | 5.5 |
| 0.6B 4-bit | 244 → 402 (1.65x) | 0.020 → 0.016 | 4.9 |

Decode throughput of the 8-bit 1.7B model is 3.3 times what it was. With speculative decoding on, the total time for the corpus fell to about 190 seconds. The 8-bit 1.7B model sped up by about 1.9x and the 4-bit 0.6B model by 1.24x. The next table gives the time to the final transcript per clip.

| Audio length | Clips | 1.7B 8-bit, time per request (s) | Speedup | 0.6B 4-bit, time per request (s) | Speedup |
|---|---:|---|---:|---|---:|
| 0–5 s | 130 | 0.38 → 0.23 | 1.66x | 0.11 → 0.10 | 1.12x |
| 5–10 s | 76 | 0.52 → 0.33 | 1.57x | 0.15 → 0.14 | 1.07x |
| 10–20 s | 153 | 1.04 → 0.56 | 1.86x | 0.28 → 0.23 | 1.24x |
| 20–80 s | 33 | 4.49 → 2.29 | 1.96x | 1.25 → 0.92 | 1.35x |
| All (p50 / p90) | 392 | 0.62 → 0.41 / 1.52 → 0.75 | **1.83x** | 0.18 → 0.17 / 0.39 → 0.31 | 1.24x |

With speculative decoding on in Voxt, the median wait over 150 utterances on an M4 fell from 1,502 ms to 915 ms, a reduction of 615 ms per utterance. The mean improved 1.72x (1,721 → 1,003 ms), and 1.87x on the 24 long recordings. In a comparison on an M5 Max, turning speculative decoding on cut Voxt's P95 insertion latency from 0.55 s to 0.21 s.

Speculative decoding has limits. Decoding is only part of a request: over the whole corpus the 8-bit 1.7B model spent about 250 seconds, 115 of them in the encoder and prefill, and speculative decoding only touches the decoding that follows. With 463 dictionary terms, prefill takes most of the final pass, and the speedup from speculative decoding drops from 1.76x without a dictionary to 1.27x. The gain is also smaller for the 4-bit 0.6B model, where plain decoding already reaches 244 tokens/s and speed is limited more by the chain of dependent dispatches on the GPU. The later sections address each of these.

### 4.4 GPU kernel optimization (PR #4181–#4190)

Before turning to reuse, we tried optimizing the GPU kernels and wrote a set of Metal kernels by hand. Most of these custom kernels stayed on an experimental branch and were never merged, because recognition became fast enough not to need them. This section records those experiments.

The kernel changes that did reach the main branch cut the median wait on the M4 from 915 ms to 770 ms, and from 1,316 ms to 949 ms on the long recordings. They mostly reduce computation, call ops MLX already has, and patch MLX, as listed below.

| Change | PR | What it does |
|---|---|---|
| Half-precision audio encoder | #4190 | Converts the encoder's weights, inputs and position encodings to FP16 at load instead of promoting to FP32 on every request |
| MLX's fused ops | #4187 | Uses `fast::rope`, SDPA and a shared RMSNorm in place of hand-written rotation tables, norm and attention |
| Queued decode | #4188 | Encodes step n+1 while step n runs; evaluates the decoder layer by layer only past 32 tokens; shares batched greedy decoding |
| Quantize at load | #4189 | Quantizes decoder layers and the output projection layer by layer at load |
| MLX patches | #4181 | Reuses Metal buffers still held by an executing command buffer; MLX's SIMD GEMV kernel for up to 16 rows, extended to 6-bit weights |
| Window reuse across live refreshes | #4182 | Reuses encoder rows and KV entries of completed 8 s windows at each refresh |

Beyond these, we wrote a set of experimental Metal kernels: quantized GEMM, fused convolution and decode attention. On the 392 CI clips plus 32 joined clips, the M5 Pro, M6 and M5 Max ran 1.16–1.43x faster with NAX off and 1.28–1.57x faster with it on. “The tuned build” below refers to this experimental configuration.

#### 4.4.1 Where recognition spends GPU time

Before writing kernels there is a basic question to answer: where does the GPU time go? The experiments that follow all build on the answer. Inference speed is limited by three things: memory bandwidth, compute, and the fixed cost of each submission to the GPU.

Qwen3-ASR handles a request on the GPU in three steps. The **encoder** runs three convolutions, then a Transformer processes the log-mel frames in 8-second windows of 104 rows each. **Prefill** runs the quantized decoder over the whole input at once to fill the KV cache. Each second of audio is about 14 audio tokens, plus about 10 template tokens, so a 30-second recording comes to about 410 rows. In ordinary **decode**, each forward pass produces one text token.

During decode, each token requires reading the full decoder weights from memory and multiplying them by one row of activations. Reading far outweighs computing, so **decode is limited mainly by memory bandwidth**. This QMV reads about 1.40 GB per step for the 6-bit 1.7B model and about 335 MB for the 4-bit 0.6B model. The M4's peak read bandwidth is 98.2 GB/s, so one pass over the weights alone takes at least 14.3 ms and 3.4 ms.

Prefill is the opposite. With 42–410 rows at a time, the same weights read once are used against many rows, which spreads the cost of reading, so **prefill is limited by compute**.

Then the third. **A small model on a large GPU often spends a good deal of time waiting for the previous computation to finish.** Each decode step has about 150 dependent GPU dispatches, with about 1.7–3 µs of waiting between neighboring ones. On the M5 Max, the measured decode speed of the 0.6B model is only 57% of what memory bandwidth alone would allow.

One hardware factor remains. **NAX**, short for Neural Accelerator, is the neural network acceleration unit built into the GPUs of the M5 and later, and programs reach it through the TensorOps API of Metal Performance Primitives. The MLX we tested enables NAX on macOS 26.2 with generation-17 (M5) and later GPUs, where dense and quantized matrix multiplication run about four times faster.

#### 4.4.2 Encoder

##### FP16 encoder

Every request used to promote the encoder's computation to FP32, but the encoder does not necessarily need that much precision. We lowered it to FP16 and to BF16 and tested both models on the M4 with 18 short clips of 2–9.5 seconds. The encoder stage of the 1.7B model fell from 68.3 ms to 34.8 ms, almost exactly half. End-to-end results are below.

| Model | FP32 → FP16 (ms) | Gain | Gain with BF16 |
| --- | --- | ---: | ---: |
| 0.6B | 178.5 → 150.8 | 15.5% | 14.3% |
| 1.7B | 526.8 → 476.3 | 9.6% | 8.9% |

Lower precision often comes with lower recognition quality, but on Qwen-ASR the recognized text barely changes: against FP32, 376 of 392 clips have identical text, language and token count, and total errors on English, Mandarin and mixed Chinese-English audio stay at 121, 399 and 108.

##### All tokens at once, with stacked q/k/v

The encoder's matrix multiplications already reach 66–76% of peak FP16 throughput. But a profile showed that the last, partial window holds only 19% of the tokens (72) and yet takes 26–31% of the matrix multiplication time, because it is multiplied separately. So the tuned build runs the position-wise layers over all tokens together, with attention still grouped into equal-length windows, and stacks q, k and v into one projection at load. The computation is still delegated to MLX.

We tested this on 12 clips chosen by length bucket (3–29 seconds). Encoder time fell 17% (0.6B) and 15% (1.7B) on the M5 Max and 10% on the M4 Pro; end to end the gain was 1–4%, and up to 7% for 10–20 s clips.

##### Convolutions on NAX, and a fused conv1

With NAX making matrix multiplication faster, what bottleneck is left? Once NAX sped up matrix multiplication in MLX 0.32.4, convolutions accounted for 54–66% of encoder time. A convolution is not itself a matrix multiplication, so to use NAX it has to be rewritten as one. We tested three routes: unfolding the input with `im2col` and calling MLX's `matmul`; the `convolution2d` that Metal Performance Primitives provides; and an implicit GEMM built on `matmul2d` that reads the input through two alternating buffers. We compared them on the M5 Pro, M6 and M5 Max.

With im2col, conv2 ran 2.2–2.8x faster and conv3 2.0–2.9x faster, but each 30 s clip needed 207 MB of temporary space; a per-tap matmul was slower than im2col. Implicit GEMM beat `convolution2d` by 7–10% on conv2 and 3–12% on conv3, reached 84–88% of the NAX peak (against 77–79%), and was 3.6–3.9x faster than MLX's convolution. So the tuned build uses implicit GEMM. In the runtime, the resulting `conv_gelu_nax` kernel (conv2/3, with bias and GELU fused in) gave the following speedups (0.6B).

| Machine | Encoder time (ms) | End to end |
| --- | --- | ---: |
| M5 Pro | 21.3 → 12.8 | 6.9% |
| M6 | 31.5 → 20.5 | 5.8% |
| M5 Max | 11.9 → 8.5 | 3.0% |

For 1.7B the end-to-end gain was 1.9–2.9%.

conv1 is a different case. It has a single input channel, so we wrote a separate convolution kernel for it that does not use NAX (`conv_gelu_single_channel`), in which one thread computes 4 pixels × 8 output channels. On the M5 Pro it processes a 29 s clip in 0.63 ms, against 2.23 ms for MLX's conv + add + GELU.

#### 4.4.3 Prefill: quantized GEMM

After the encoder comes prefill. As noted above, prefill is limited by compute, so many of the attempts here go after one question: can the floating-point throughput inside QMM (quantized GEMM) get close to the hardware limit?

##### Shape-specialized tiles without NAX

Without NAX, MLX's QMM uses 32-row tiles, so prefill time rises in steps of ceil(M/32); on the 18 short clips, about 17% of the rows were padding. The tuned QMM covers the whole prompt with tiles at a 16-row granularity, picks tile width and split-K per product, and fuses QKV and gate/up.

We tested on the M4 Pro, M5 Pro, M5 Max and M6 with NAX off. The first version cut one prefill replay from 75.3 ms to 68.9 ms (−8.57%) and contributed 1.59% end to end on top of the QMV work.

| Prompt rows | Prefill stage reduction |
| --- | ---: |
| 42 | 26.4% |
| 61 | 9.1% |
| 85 | 8.9% |
| 100 | 17.9% |
| 146 | 5.9% |

On larger machines with NAX off the gain shrank: the prefill stage improved by only 0.1–4.0%, and the whole prefill ended up at 0.97x of MLX. The issue there is that once the prompt is long enough, MLX's own tiles already fill the GPU.

##### Register MMA with in-tile K reduction (after MLX PR #4712)

Split-K has to merge the partial sums once more, which is an extra dispatch. Can that be done inside the threadgroup? The idea comes from MLX PR #4712. We ported its slice layout and register reuse to 4/6-bit affine-quantized weights in groups of 64 values. The kernel covers the whole prefill and merges the partial sums along K inside the threadgroup, which removes the separate split-K merge dispatch.

On the M4 we swept the kernel over 42–146 rows with both models, then ran a before-and-after comparison in the worker on 18 clips. The kernel was 5.8–12.1% faster. Prefill dispatches for 0.6B fell from 821 to 625, the replay from 27.3 ms to 22.9 ms, and 1.7B with 4-bit weights gained 4.17% end to end.

##### Choosing NAX kernels for prefill

Now the machines with NAX. The problem here was MLX's choice of kernel: it sent the transposed prompt products down a non-NAX split-K path instead of using the hardware accelerator. On the M5 Pro, the o product of the 0.6B model at 146 rows took 143 µs on the non-NAX kernel and only 65 µs on the NAX kernel.

Building on MLX's NAX kernel we wrote `nax_qmm` and `nax_qmm_gated`, adding split-K, QKV segments and a gated epilogue: 64×64 tiles, 2×2 simdgroups, and K split until the grid reaches 192 threadgroups. Results on the M5 Pro, M6 and M5 Max are below.

| | MLX NAX → ours (ms) | End-to-end time |
| --- | --- | ---: |
| M5 Pro 0.6B | 22.1 → 16.5 | −4.4% |
| M5 Pro 1.7B | 52.2 → 45.3 | −2.3% |
| M6 0.6B | 27.3 → 20.2 | −3.8% |
| M6 1.7B | 63.3 → 54.6 | −1.8% |
| M5 Max 0.6B | 13.4 → 11.6 | −2.5% |
| M5 Max 1.7B | 24.9 → 21.9 | −2.0% |

##### Porting MLX's staged NAX tile

MLX's unreleased code (upstream #4682) has a staged NAX tile: double-buffered weights, one barrier per K step, activations prefetched from device memory into registers, and 4 simdgroups × 16 rows. Double-buffered weights and register prefetch are the two things our tile lacked. We first compared it kernel by kernel and end to end, then ported the staged tile into `nax_qmm` while keeping the QKV and gate/up fusion.

Before the port, the upstream kernel was 11–29% faster than ours on o, down and gate/up on every machine; our fused QKV was faster only on the M5 Max (21–26%). The table compares kernels after the port. Numbers are changes relative to upstream, and negative means faster than upstream.

| Kernel, relative to the upstream branch | M5 Pro 0.6B / 1.7B | M6 0.6B / 1.7B | M5 Max 0.6B / 1.7B |
| --- | ---: | ---: | ---: |
| Ported tile, fused | −7% / −4% | −9% / −4% | −17% / −12% |
| Ported tile, not fused | +1% / 0% | −3% / +2% | −2% / −1% |
| Old 2×2 tile, fused | +13% / +22% | +13% / +19% | 0% / +12% |

End to end, the ported tile is 2.0–2.9% faster than the old tile and 0.3–3.6% faster than the upstream branch. In the final NAX-on build, switching to the prompt tile made prefill 25–41% faster and requests 1.7–5.8% faster.

#### 4.4.4 Decode

Decode reads the full weights once for every token, so it is limited by memory bandwidth. But when a small model runs on a larger GPU, bandwidth is plentiful relative to the model, and GPU dispatch becomes the biggest drag. With both in mind, we first tried to bring the kernels closer to the bandwidth limit, then estimated the floor set by dispatch overhead.

##### Tuning QMV

The main computation in decode is **QMV** (quantized GEMV). To see how much time it takes, we captured a trace of three consecutive decode steps on the M4: 591 QMVs took 97.5% of GPU time, with gate/up at 40.8%, down at 20.9%, q/o at 15.4%, the output head at 13.2% and k/v at 7.3%. The GPU was reading at about 57 GiB/s, and the **limiters** for address generation and instruction throughput were already at 84% and 76%.

We first tried reducing unpacking and addressing. Each lane reads 16 quantized values through aligned 32-bit words, and the input is pre-scaled by bit position so that a mask can replace a shift. We also chose the SIMD-group row count, the split along K and the threadgroup shape for each product, and merged QKV and gate/up.

The first form was “packed6” plus a threadgroup-level split along K, which brought the limiters down to 52% and 48% and shortened decode replay by 3.94%. The table gives the final results for each product on 1.7B.

| Product (M4, 1.7B 6-bit) | MLX | Tuned |
| --- | ---: | ---: |
| QKV | 146.9 µs | 122.7 µs (−16.4%) |
| o | 107.1 µs | 88.6 µs (−17.3%) |
| gate/up + SiLU | 209.2 µs | 194.0 µs (−7.2%) |
| down | 112.6 µs | 105.4 µs (−6.5%) |
| head | 2,708.7 µs | 2,443.2 µs (−9.8%) |

QKV and o gained the most, the MLP and head less. The decode stage as a whole improved by 4.1–5.5%, and the read rate reached about 93 GB/s. Counting the prefill tile and encoder GEMM changes as well, the tuned build was 8.16% faster end to end on 1.7B than the build that only moved the encoder to FP16 (412.6 → 378.9 ms).

At this point it is worth asking how much room is left. Stock MLX's QMV on 1.7B already used about 90% of the M4's measured read bandwidth, and the tuned build is close to that ceiling. Going faster means reading fewer weights per step, or producing several tokens per pass over the weights.

##### Fusing small kernels

With the products optimized, what is left in decode? The tuned 0.6B decode still issues about 427 dispatches per step: 113 products, 113 RMSNorms, 84 RoPE and attention kernels, 56 cache writes and 56 residual adds. Each small kernel takes 5–9 µs in a chain on its own and about 1 µs in the real pipeline. Can they be merged to cut the number of dispatches?

We tried these fusions: folding the residual add into the epilogue of o and down; one kernel for q/k RMSNorm, RoPE and the cache write; folding the layer norm into the product that follows; a decode attention kernel; and a two-stage argmax on the GPU. The table lists the effect of each.

| Fusion | Result |
| --- | --- |
| Extension fusing QKV + q/k RMSNorm + RoPE (1.7B 6-bit) | From 397.1 to 385.0 ms (3.05%) against the build that only changes the encoder to FP16; all 392 transcripts identical |
| Residual folded into o/down | Decode +0.4–1.8% on the M4; −0.4% to +4.2% on the M5/M6 |
| q/k norm + RoPE + cache write in one kernel | With the residual fusion: 0.6B 5.217 → 5.041 ms per step, 1.7B 16.906 → 16.652 ms |
| RMSNorm folded into each product | Decode +0.6–6.5% |
| Decode attention kernel (writes the cache in place) | Decode +1.5% (M6 1.7B) to +21.2% (M5 Max 0.6B); up to 17.8% end to end |
| Two-stage argmax | Decode +0.2–1.7% |

MLX's own single-token attention on the M4 costs roughly a fixed 7.6 µs per layer plus 0.052 µs per k, so most of the cost is fixed.

Cutting dispatches helps the 0.6B model on the M5 Max the most, because there the GPU is often waiting for the previous piece of work. The 1.7B model on the M6 spends most of its time reading weights, and the three fusions together made decode only 2.7% faster.

##### The floor set by dependent dispatches

After the fusions we estimated the floor for decode time. We first worked out from peak bandwidth the minimum time one pass over the weights takes per step and compared it with the measured time per step. Then we removed the barriers between dispatches and timed again; the time that disappeared is the cost of waiting on dependencies. Without barriers the results are wrong, so these numbers are for timing only.

| | M5 Max | M4 Pro |
| --- | ---: | ---: |
| Measured time per step | 1.076 ms | 1.89 ms |
| Minimum time from bandwidth (share of ideal throughput reached) | 0.612 ms (57%) | 1.391 ms (74%) |
| All barriers removed, timing only | 0.68 ms (90%) | 1.46 ms (95%) |

On the M5 Max the measured throughput is only 57% of ideal, and it returns to 90% with the barriers removed. That gap is about 0.43 ms per step and comes from about 148 dependencies at about 3 µs each. One dependency costs 1.7–3.0 µs; the rest of the time goes to starting and finishing each kernel.

The gap is smaller on the M4 Pro (74% to 95%). With barriers removed and timing only, most later measurements reached 94–100% of peak read bandwidth, and 0.6B on the M5 Pro reached 87%. The 1.7B model reached 84–95% of the ideal throughput implied by bandwidth. Also, over 12 clips the M5 Pro has about 13% more bandwidth than the M4 Pro, yet the two decode 0.6B in nearly the same time, 79.6 ms and 79.0 ms.

So for 0.6B on the M5 Max, improving individual kernels still leaves decode below 80% of the limit implied by bandwidth. If every dependency cost its measured minimum, a full request in this configuration could in theory take 17% less time, and 2.5–7.6% less in the others. The approaches we tried realized only about 10–20% of that. Kernel fusion reduces the number of dispatches directly; guessing template tokens and speculative decoding make the runtime execute fewer decode steps.

CUDA's PDL lets neighboring dependent kernels overlap their launch, but Metal has no equivalent interface, so we had to leave it there.

#### 4.4.5 Guessing the start of the reply

The changes so far all make each decode step faster. Another way is to run fewer steps: each step is still expensive after tuning, and some tokens do not need the model to generate them.

With automatic language detection, the model's reply usually starts in a fixed format: `language`, then the name of the detected language, then `<asr_text>`, and only then the transcript itself. `language` and `<asr_text>` are template tokens and almost never vary; only the language name needs the model's judgment. Since the two template tokens can be predicted in advance, there is no need to run a full decode step for each.

In practice, prefill carries one extra row at the end of the prompt with the guessed `language`, so that forward pass yields the language name directly. The next forward pass takes two rows, the language name just obtained and a guessed `<asr_text>`, and outputs the first token of the text. The opening that used to take three decode steps now takes one. A guess can be wrong, so the runtime checks that each guess is the model's top-scoring token at that position; on a miss it rolls the cache back and recomputes from the correct token. The result is therefore the same as step-by-step greedy decoding. This is the same kind of idea as the speculative decoding in section 4.3, with a fixed template in place of the tokens a draft model would generate.

On 1.7B the guess saved 33.9 ms with MLX's kernels (412.3 → 378.4 ms, 8.2%) and 34.1 ms with the tuned kernels (377.2 → 343.1 ms, 9.0%), about two decode steps' worth. On 0.6B it saved 8.5 ms (6.2%).

On 1.7B, verifying two predictable tokens saved about two decode steps, which is on par with what the whole set of tuned kernels saved in this round of experiments.

### 4.5 Reusing the live preview at stop (PR #4589)

The sections so far all make the same computation faster. This one reduces the amount of computation: whatever was computed while the user was speaking is not recomputed after stop.

While the user speaks, the screen shows a **live preview**: the recognition model's current text for what has been said so far, updated about once a second. So by the time the user presses stop, the model has already encoded most of the audio once and written most of the text. But the early final pass knew nothing about any of that. It encoded, prefilled and decoded from scratch, redoing work that had just been done. Our approach is to cache what the live session computes and reuse that cache in every later preview refresh and in the final pass after stop.

The audio encoder computes attention inside each 8-second **window**, and windows do not depend on one another. So once a window is complete, its encoding no longer changes when new audio arrives, and its encoder rows and KV entries can be reused directly.

“No longer changes” has a hidden condition, though: the log-mel features fed to the encoder must be the same as last time. **Log-mel** features are obtained by cutting the audio into very short frames, computing the energy in each frequency band per frame, and taking the logarithm; they are the encoder's input. These features have a floor, and a single loud sound can raise the log-mel floor for the whole recording and invalidate the windows cached earlier, so we have to check the features every time. A preview refresh processes only the newly received audio, and during prefill it verifies the previous preview's tokens as candidates.

The final pass reuses the same cache. A concrete example shows what it can reuse.

Suppose the user speaks for 30 seconds and presses stop. With 8-second windows, the first 24 seconds are exactly three complete windows, and a tail shorter than 8 seconds is left over. The figure shows what has to be done at that moment.

<p align="center">
  <img src="images/voxt-reuse.svg" alt="The work at stop for a 30-second recording. Without reuse, the final pass re-encodes, prefills and decodes the whole recording. With reuse, the first three complete 8-second windows keep the encoding and KV cache the live preview already computed, the preview text goes to the recognition model as candidates to check, and only the audio in the last partial window is processed from scratch." width="85%">
</p>

*At stop, the live preview has already computed most of the content. The final pass reuses its encoded windows, KV cache and text, and processes only the last short stretch from scratch.*

In the figure, without reuse all 30 seconds are encoded, prefilled and decoded again; with reuse the first three windows are used as they are (when the features match), the preview text is handed to the recognition model to check, and only the last short stretch is processed from scratch. Specifically, the final pass can reuse three computations from the live session.

1. **The preview supplies candidate text for the final pass.** The final request passes the preview to the runtime as `guessed_text`. Prefill keeps the prefix that matches the recognition model's greedy choices and drops the rest.
2. **Complete windows supply encodings and KV entries.** For the three complete windows in the example, the final pass reuses their encoder rows as long as the log-mel features match. If the prompt ahead of the audio also matches, the KV caches of both the recognition model and the draft model can be reused too. The feature check is the one described above.
3. **The dictionary is processed ahead of time during recording.** Dictionary terms go into the recognition request as hints; with many terms the prompt is long and prefill is expensive. The live session prefills the final prompt 256 tokens at a time while the user is still speaking, then processes complete audio windows. The final pass can use these caches directly.

To see how much faster a preview refresh can be, we compared mean refresh latency on 12 clips of up to 30 s. The table gives the speedup over decoding again from scratch.

| Clip length | 0–8 s | 8–16 s | 16–24 s | 24–30 s |
|---|---:|---:|---:|---:|
| Reuse, plain decoding | 1.07x | 1.77x | 2.06x | 2.90x |
| Reuse, with speculative decoding (15 clips of 10–31 s) | 1.04x | 1.79x | 2.39x | 3.12x |

The longer the audio, the larger the speedup, as one would expect: the more windows can be reused, the more is saved. Guessing alone gave 1.08–1.17x. With speculative decoding, the draft model's context at the same positions is kept as well, and mean refresh time fell from 127 ms to 82 ms.

The final pass was tested on 75 recordings. The table shows what each part contributes.

| Final pass | No dictionary | 30 terms | 463 terms |
|---|---:|---:|---:|
| No reuse, mean ms | 489 | 598 | 2,714 |
| Preview text as a guess | −14% | −11% | −4% |
| Window and cache reuse | −30% | −7% | −1% |
| Both | −44% | −17% | −5% |
| Background prefill | – | −42% | −84% |
| Prefill plus guess | – | −52% | −87% |

*Change in total wait.*

In the two dictionary columns, the dictionary changes the start of the final prompt, so the preview's KV cache no longer applies and window and cache reuse gains little; the encoder rows can still be reused, and background prefill prepares matching KV for the final prompt. Recordings under 8 seconds have no complete window, so all of their gain comes from verifying candidate text.

### 4.6 Piece reuse for long dictations (PR #4593)

But what if the user keeps talking for a minute or two?

Once a recording passes 60 seconds, the runtime finalizes pieces while the user is speaking. A cut can fall at a pause found by Silero, or at the quietest point once a piece has grown to 45 seconds. Earlier pieces are sent for recognition during speech, and after stop the final pass only has to handle the tail after the last cut.

But the reuse from the previous section does not work for the tail. The live session's cached 8-second windows are counted from the start of the recording, while the tail starts at the last cut, so the windows do not line up and the cache cannot be used. The final pass had to re-encode and prefill the tail, and recompute the dictionary as well: for a tail of 28–44 seconds, the wait was 1.3 seconds without a dictionary and 3.6 seconds with 463 terms.

For the cache to line up with the tail, the session needs to know where the final pass will start. We added a live message for this, `final_start {start_sample}`: at each cut, Voxt sends the new cut point to the session. The session keeps the dictionary's KV, discards the windows computed from the old start, and prefills 8-second windows from the new one. In addition, every preview now checks the cached windows against the current log-mel features, where before they were checked only when a new window completed.

We tested with 8 recordings of 64–77 s, with 28–44 s remaining and the request for the last piece still in flight at stop. The table gives the final-pass time for the remainder in ms.

| Final pass on the remainder | No dictionary | 463 terms |
|---|---:|---:|
| Before | 1,262 | 3,618 |
| Dictionary KV reuse only | – | 1,456 |
| + windows | 817 (1.54x) | 1,042 (3.47x) |
| + log-mel rechecked at every preview | **716 (1.76x)** | **879 (4.12x)** |

### 4.7 Background decoding and realigning the preview (PR #4747, #5072)

After piece reuse, two things still cost time after stop: candidate text is thrown away at the first disagreement, and decoding does not start until stop.

When checking candidate text, the runtime used to keep it only up to the first token that did not match, even if the text matched again later. Suppose the preview got one punctuation mark wrong in the middle and was otherwise identical to the final text. The final pass would stop at that punctuation mark and throw away the long run of identical text after it. So we introduced **realignment**: after a disagreement, keep searching forward to see whether the preview lines up with the final text again, and if it does, the candidates after that point can still be verified.

To estimate the gain, we took 917 final transcripts on the M4, split them into five groups by recording length, and looked at how much of the text the candidates could cover.

| Length group | Matching prefix only | With runs of four or more matching characters after a disagreement |
|---|---:|---:|
| Group 1 (0–8 s) | 81% | 96–97% |
| Group 2 | 58% | 96–97% |
| Group 3 | 46% | 96–97% |
| Group 4 | 33% | 96–97% |
| Group 5 | 29% | 96–97% |

The longer the recording, the less a prefix alone covers; continuing to look for runs of four or more matching characters after a disagreement covers 96–97% in every group. Recordings whose prefix matched almost completely had a median wait of 202–335 ms, and the rest 324–997 ms. So we had the runtime match the last two confirmed tokens in the preview and continue verifying from after the disagreement.

The prototype verified up to 32 preview tokens per round in place of the draft model's candidate block: it started with 16, doubled when all passed, and otherwise halved down to a minimum of 4; when none was accepted, the next round went back to the draft model. On 40 recordings, the mean wait fell from 527 ms to 466 ms (12% lower). The five length groups sped up by 0.96x, 0.99x, 1.10x, 1.20x and 1.18x. 59% of guess rounds had tokens accepted, keeping 6.7 per round against 4.4 for speculative decoding.

The shipped version works a little differently and realigns the candidates on the last two confirmed tokens. After alignment it verifies at most 16 rows per round, which lets MLX pick the QMV kernel designed for few-row inputs; prefill takes up to 32 candidates, filling the last 32-row tile.

The second change moves decoding into the background. Every 8 seconds, a worker copies the already prefilled session state and decodes the audio accumulated since the start of the current piece. The final pass takes that text, drops its last four tokens, and adds candidates from a later preview.

Finally, the overall speedup. Measured with the settings used when revision is on, the median wait from stop to the final transcript over the 150 test utterances fell from 341 ms to 226 ms and the P95 from 913 ms to 365 ms; on the 24 long recordings of 44–118 seconds it fell from 623 ms to 234 ms, with neither English WER nor Mandarin CER rising.

### 4.8 The wait for the final transcript on long recordings

The numbers so far all come from recordings of a few dozen seconds. If someone talks for several minutes straight, is the wait after stop still this short?

The existing test set has nothing that long, so we made our own data: inserting one second of silence between utterances, we joined 12 recordings of 5, 10 and 20 minutes, two in English and two in Mandarin at each length.

The table gives the wait and error rate at the three lengths.

| Length | Baseline | WER | CER | Accelerated build | WER | CER |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | 1,382 | 6.31 | 4.83 | **202** | 5.80 | 4.49 |
| 10 min | 1,818 | 7.32 | 4.34 | **239** | 4.66 | 4.18 |
| 20 min | 2,212 | 6.42 | 4.18 | **227** | 4.69 | 4.06 |

*Waits are medians in ms; WER and CER are percentages. The baseline is plain decoding with recognition only; the accelerated build is the last row of section 4.1, simulating revision being on.*

From 5 to 20 minutes, the accelerated build's wait stays between 202 and 239 ms, while plain decoding goes from 1,382 ms to 2,212 ms. Accuracy differs very little.

In the figure below each recording is a point, and the horizontal axis is the length of audio the final pass still has to process at stop.

<p align="center">
  <img src="images/voxt-runtime-wait.svg" alt="Wait from stop to the final transcript against the audio left at stop, one point per recording, for plain decoding and the accelerated build, with fitted lines for recordings without and with pieces." width="85%">
</p>

*One point per recording. The horizontal axis is the audio the final pass still has to recognize at stop: the whole recording when there are no pieces, and the remainder after the last piece once there are.*

Once a recording passes a certain length, Voxt finalizes the earlier parts into pieces one after another while the user is speaking. By the time stop is pressed those pieces are done, and the final pass only has to process what is left after the last one. So for a long recording, what determines the wait is how long that remainder is, not how long the recording is in total.

We fitted the wait on that basis. Let $`T`$ be the total length of the recording and $`r`$ the length of audio after the last piece that still has to be recognized at stop, both in seconds. Without pieces, the final pass covers all $`T`$ seconds; once pieces start, it handles only the $`r`$ seconds after the last one. Plain decoding does recognition only and starts cutting pieces past 60 seconds, so $`r`$ is usually at most about 45 seconds; the accelerated build simulates revision being on and cuts pieces from about 20 seconds, so $`r`$ is at most 25 seconds. Fitting the median wait for plain decoding ($`w_{\text{plain}}`$) and the accelerated build ($`w_{\text{fast}}`$) separately gives the estimates below, in milliseconds.

```math
w_{\text{plain}} \approx \begin{cases} 37 + 104.9\,T & \text{no pieces} \\ 258 + 97.3\,r & \text{with pieces} \end{cases} \qquad w_{\text{fast}} \approx \begin{cases} 192 + 2.7\,T & \text{no pieces} \\ 188 + 4.0\,r & \text{with pieces} \end{cases}
```

With plain decoding, each extra second of audio to recognize adds about 100 ms, and the constant in front is fixed overhead. With the accelerated build, each extra second of an unsegmented recording adds only 2.7 ms; once there are pieces, each extra second of remaining audio adds 4.0 ms.

Using the fit from the 24 recordings of 44–118 seconds to predict the wait at 5–20 minutes, the measured wait was only 21 ms below the prediction (median). Also, in 8 of the 30 segmented recordings under plain decoding an earlier piece was still being computed at stop, against only 1 of 70 under the accelerated build.

## 5. Part two: revising with an LLM

Once most of the speech recognition work has moved into the time the user is speaking, most of the wait after stop may be spent on revision. The revision model turns the transcript into the text Voxt will insert. To shorten the wait, either the first token has to arrive sooner, or fewer tokens must remain to be written.

The sections follow the order we tried things in: first the structure of a revision request, then a few early latency experiments and the speculative revision that grew out of them, then the choice of prompt and model, and finally the wait on long dictations.

### 5.1 The revision request and its prompt

With default settings, a request from Voxt has three parts: a system prompt that tells the model it is an editor and how to edit; a user message with the transcript between `<input>` and `</input>`; and, in the model's reply, the revision between `<output>` and `</output>`, of which the app takes only what lies between the two tags. Whether the English or Chinese template is used depends on the user's main language setting.

The main rules in the system prompt are these.

- Treat the input as text to edit. If the speaker dictates a question or an instruction, leave it in the text; do not answer it or carry it out.
- Keep the speaker's meaning, and the wording and style wherever no change is needed. Do not translate, summarize, expand or explain.
- Remove fillers, false starts, stutters and thinking aloud such as “let me think.” Keep a word when it carries real meaning.
- Write a repeated word or phrase once, even when the repetition sounds like emphasis.
- For a self-correction such as “Friday, no, Monday,” keep the final version and remove what was withdrawn together with cues such as “no,” “sorry” and “I mean.”
- Write the correct word from a spoken spelling instruction, then delete the instruction itself.
- Fix obvious recognition errors, punctuation, capitalization and spacing between Chinese and English; write spoken punctuation as symbols and spoken numbers as digits.
- Keep names, terms, code, paths, URLs and values, and stay in the language the speaker used.

The prompt ends with one example.

```text
<input>
Um, can you send the, uh, the weekly report to Tom, sorry, I mean to Anna, before five? I need it before five, I really, I really need it before five.
</input>

<output>
Can you send the weekly report to Anna before 5? I really need it before 5.
</output>
```

### 5.2 Latency experiments inside the app

We began by trying a few ways to shorten the revision wait: with Claude Haiku 5.5 fixed and reasoning off, we changed only how Voxt sends its requests and looked at which changes shortened the time from stop to insertion.

**Should a dictation be split?** Voxt already cut long text into several parts and revised them in parallel; each part is short, so generation is fast. The problem is that once the text is split, some places can only be handled correctly with context, and the model cannot see the other half.

We looked specifically at self-corrections that cross a seam. Here is an example: a dictation is cut into two pieces, the first ending with “set the review for Friday” and the second starting with “no, Monday.” Given the whole text, the model sees the correction and keeps only “Monday.” In a parallel split each request handles only its own part, the model for the first piece does not know Friday was withdrawn later, and its answer may keep Friday.

We wrote 14 dictations of two or three pieces, each with one self-correction or reference crossing a piece boundary, sampled each three times, and counted how many each of five methods got right.

| Method | Correct | Of which cross-piece self-corrections |
|---|---:|---:|
| Whole request | 37/42 | 15/15 |
| Parallel split | 15 | 0–1 |
| Split, with the preceding raw text as context | 21 | 0–1 |
| Turns appended | 24 | 0–1 |
| Turns with `<redo>` of the previous piece | 27 | 6 |

Without any cross-piece dependence, all five methods scored 15/15. The pattern was the same on Claude Sonnet 5.5, so the failures at seams are structural and not a matter of the model.

**Finalizing recognition pieces earlier.** On 278 longer recordings, moving the first piece from 60 seconds up to 20 seconds lowered the English error rate from 7.49% to 5.84%; the change in the Mandarin error rate was not significant (+0.22 percentage points).

**When the preview and the final transcript differ, is it enough to change only what differs?** While the user speaks Voxt has a live preview, and it can ask for a revision of the preview text ahead of time, but the final transcript often differs slightly from the preview. We first tried edit lists: having the model output only `original => replacement` pairs took 238 tokens, where rewriting the whole text takes just 121. The median wait rose from 904 ms to 1,319 ms, and 24 requests had to fall back. Numbered clauses also took 141 tokens and edited worse. So we changed approach and patched the cached result directly with the corresponding words from the final transcript. Of 71 text pairs, 58 could be reused, 17 of them with a patch. Of the 17 patched results, 11 were word-for-word identical to a fresh request, while repeating the same fresh request gave 14 identical. This patching later went into section 5.3.

**Sending the parts of an already split text in parallel.** Sending the parts to remote Haiku at the same time cut the median wait from 2,056 ms to 1,106 ms for two parts and from 4,397 ms to 1,268 ms for four.

**Opening the connection early.** When recording starts we send a `HEAD` to the base URL, which brought the first token on a new connection from 571 ms down to 502 ms. But an idle connection can still be reused after 30–120 seconds, so connecting ahead only helps the first dictation after a longer break.

**Not calling the model.** If the transcript is already clean, there is no need to call the model: when the final transcript has nothing to clean up (no fillers, repetitions or numbers to rewrite), Voxt inserts it as is. In an offline check over all 917 AASR-Bench utterances this skipped 113, of which 111 were skipped correctly. In a session replay of the 150 test utterances it skipped 12 of the 150, and the score did not change.

| Model | Score | Skipped clips, wait (ms) | Overall median (ms) |
|---|---|---|---|
| Haiku | 74.2 → 74.2 | 639 → 225 | 800 → 758 |
| Sonnet | 76.6 → 76.8 | 1,283 → 225 | 1,435 → 1,413 |

The 12 skipped clips saved a lot of waiting each, but they are a small share and the overall median barely moved. There was also one wrong skip: a transcript that only needed a spacing fix. So we did not merge it.

Of these ideas, “reuse, then patch” and “send the request before the final transcript is ready” both went into speculative revision later.

### 5.3 Speculative revision (PR #4618)

Recognition is already running while the user speaks, and revision can start early too. Speculative revision works like this: in a gap in the user's speech, ask the LLM with the transcript so far and store the answer; when the final transcript arrives, if it does not differ materially from the text that was sent, use the stored answer. With streaming recognition and a remote LLM, Voxt can send the revision request before the final transcript is ready. Once recognition finishes, the app reuses or patches the cached result, or asks again, depending on how much the input changed.

Take one dictation as an example. The user says a passage and pauses for half a second in the middle. When the silence reaches half a second, Voxt sends the transcript so far to the LLM and stores the reply. The user finishes speaking and presses stop, and the recognition model delivers the final transcript. The app then compares the final transcript with the text it sent, with three possible outcomes, shown in the figure.

<p align="center">
  <img src="images/voxt-speculative.svg" alt="The flow of speculative revision. At a half-second pause in speech, Voxt sends the transcript so far to the LLM and stores the reply. After stop, it compares the final transcript with the text that was sent: if they are identical or differ only in punctuation, fillers or how numbers are written, the stored reply is used as is; if only one or two short phrases differ, the reply is patched in place; if the difference is larger, the request is sent again." width="85%">
</p>

*Speculative revision: ask once at a pause, then at stop use the reply as is, patch it, or ask again, depending on how the transcript differs.*

After stop the figure has three branches.

- **Use as is.** The text is identical, or “near”: the final transcript differs from the text sent only in punctuation, fillers or how numbers are written. The stored reply is inserted directly.
- **Patch.** When only one or two very short spans differ (at most three words on each side, within a 60-word window), the cached answer is patched in place, which we call a “correction.” This is the approach from section 5.2 of patching the cached result with the corresponding words from the final transcript.
- **Ask again.** In every other case, Voxt sends a new request.

How long a silence counts as a pause is a trade-off between the number of requests and the head start. We simulated several triggers with the app's own voice activity detector, with the stop key pressed 0.8 seconds after the end of speech.

| Trigger | p50 (ms) | p90 (ms) | Requests per recording |
|---|---:|---:|---:|
| 0.6 s after speech ends | 775 | 1,431 | |
| 0.3 s after speech ends | 583 | 1,374 | 2.0 |
| 0.15 s after speech ends | 490 | 1,343 | 3.3 |
| At every live change during speech | 396 | 1,298 | 16.5 |

The 0.6-second row only fires at stop. Further down the table the wait gets shorter and the requests more numerous: asking at every live change is fastest but takes 16.5 requests per recording. We settled on 0.5 seconds as a compromise between the number of requests and the head start.

**How does it do in real sessions?** We replayed the 150 test utterances through real Voxt sessions, with Haiku 5.5 revising and Sonnet 5.5 scoring. The latency results are below.

| Version | p50 | p90 | Official score |
|---|---:|---:|---:|
| Earlier main | 1,274 | 2,413 | 74.0 |
| main, with sentence-by-sentence live revision (#4592) | 1,199 | 2,425 | 73.9 |
| One whole request after stop | 1,231 | 2,034 | 75.9 |
| **Speculative revision (#4618)** | **804** | **1,543** | 74.4 |
| A commercial app | 555 | 761 | 75.3 |

*The commercial app's latency was measured on the same M4 with the real app, from key release to inserted text; the other rows are session replays.*

PR #4618 cut the p50 from 1,274 ms to 804 ms, with a score of 74.4. Against the commercial app, #4618 is 5.3 points higher in Mandarin (0.1 to 10.7) and 6.9 points lower in English (−11.6 to −2.3). Against main, #4618 is faster in every length group; in the group over 30 seconds the wait fell from 2,512 ms to 1,196 ms. After later fixes, with two samples, the session replay had a median of 800 ms and scored 75.4. Sending the same final transcripts directly as one request scored 75.7.

The product comparison measured speculative revision as well. On an M5 Max with the frozen build, speculative revision with Haiku 5.5 shortened the median insertion latency by 0.12 seconds with no change in rubric score.

Later, in a replay of real recordings, we isolated the contribution of speculative revision. On these 150 utterances, removing it raised the median wait from 358 ms to 688 ms. On the 36 recordings longer than 44 seconds, adding or removing it changed the score by between −2.0 and +1.0, practically no effect.

So on shorter recordings speculative revision cuts the median wait nearly in half, and the change in aggregate score is smaller than measurement noise. Long recordings are different. For recordings of 44–118 seconds, the median wait for one whole request is still 1,015 ms even with speculative revision on, and 2,121 ms at 2.3–5 minutes. Revising pieces that are already final ahead of time moves more of the generation to before stop, as later sections show.

### 5.4 The revision prompt (PR #4674)

With the wait shortened, the next thing to improve was the quality of the revision. The revision model receives the same transcript either way; how good the result is depends on the prompt and on the model.

The model made four kinds of mistake. First, thinking-aloud words stayed in (我想想 “let me think,” 就是 “I mean,” “so,” “like”). Second, the cue of a self-correction stayed in, along with both versions; examples of the pattern are “周五交。哦，不对，周四交” (“Due Friday. Oh, no, due Thursday”) and “Friday, oh no, sorry, Thursday.” Third, the model kept a phrase said twice as if it were emphasis. Fourth, spoken numbers were still written as words, for example 七点 (seven o'clock), 五月份 (May) and “two hundred.”

We added a few rules:

- Delete thinking-aloud words unless they carry meaning.
- Say a repeated phrase once, even when it is emphasis.
- Delete the cue of a self-correction together with the part it cancels.
- Compose a Chinese character from its components when the speaker spells it out that way.
- Write quantities, amounts, dates, months and times as digits.

We measured the effect with Claude Sonnet 5.5 as the judge. Haiku 5.5 did the revision, with one direct request per final transcript. The results:

| Evaluation | Before | After | Difference |
|---|---:|---:|---|
| The 150 clips whose failures we read | 75.8 | 83.5 | +7.8 (5.5 to 10.0) |
| **150 unseen clips** | 74.7 | 80.6 | **+5.9 (3.6 to 8.3)**; filter +14.8, rephrase +10.0, format +5.8, content −0.7 (−1.6 to 0.1) |
| The same rules on the DeepSeek Flash API, session replay | 70.0 | 79.2 | +9.2 (6.4 to 12.2); filter +21.8, rephrase +19.3 |

The first two rows differ only in the audio. The first is the 150-clip set we analyzed, +7.8; the second is the 150 clips used for evaluation, +5.9. Among the components in the second row, filter rose the most (+14.8), and content was −0.7. The price of the higher score is 247 more input tokens in the new prompt. Timed in the same round, the two prompts' time to first token was between 486 and 498 ms and their total time between 740 and 774 ms.

The first round of rules targeted specific errors we could find in the transcripts, and raised the held-out score by about six points. Since that worked, we tried a few more rounds of added rules, none of which we adopted in the end:

- A second round (habitual markers, repetition across a pause, never keep both versions, unit symbols, digit-by-digit strings, product-name capitalization), on a fresh 150-clip set C: +0.9, filter +4.6, rephrase +4.4, but content −1.5 (it deleted too much), and the first token came 78 ms later.
- Shortening the prompt. With the example removed and the rules shortened, the input fell from 1,262 tokens to 436. In two rounds of paired tests on each of 150 final transcripts, the first token came 40 ms earlier (25–55 ms) and the total wait was 13 ms shorter, within noise. The total score fell by **5.3 points** (−8.0 to −2.4), with rephrase falling from 64 to 52 and format from 76 to 69.

### 5.5 Choosing the revision model

Choosing a revision model comes down to two things: how well it revises, and how long the wait is from stop until the text appears. We first compared self-hosted open models, with reasoning switched on and off, then API models.

#### Self-hosted models, with reasoning on and off

We ran eight open models on the same 150 final Qwen3-ASR transcripts. The models were served with SGLang on H200s and tested with reasoning off and at the lowest reasoning level each supports; GLM-5.3-Flash has only the lowest level. Two APIs were included for reference. Requests went from the M4 through an SSH tunnel (102 ms round trip), and we measured the time from stop to the revised text. Outputs were judged by Gemma-4-31B-IT (on SGLang with the official request, temperature 0), Claude Haiku 5.5 and DeepSeek V4.1 Flash.

“Median wait” is the total time of recognition plus revision on the M4. The three columns on the right are the scores from each judge, and for every configuration the three judges are within 1.6 points of one another. The table is ordered from the shortest wait to the longest; rows marked “reasoning” or “reasoning low” had reasoning on.

| Configuration | Median wait, ms | Haiku | Gemma | DeepSeek |
|---|---:|---:|---:|---:|
| ASR only | 234 | 42.6 | 44.2 | 42.8 |
| Qwen3.6-35B-A3B | 512 | 74.8 | 75.1 | 74.7 |
| Qwen3.5-122B-A10B | 529 | 82.1 | 82.4 | 82.6 |
| Gemma 4 26B-A4B | 584 | 85.5 | 86.0 | 85.5 |
| Qwen3.8-Flash-Next | 598 | 80.4 | 81.1 | 80.2 |
| GLM-5.3-Flash (effort low) | 634 | 84.1 | 85.1 | 84.6 |
| Qwen3.8-27B | 649 | 82.2 | 83.8 | 82.9 |
| **Gemma 4 31B** | **677** | **89.8** | **89.7** | **89.1** |
| DeepSeek V4.1 Flash | 800 | 78.6 | 79.5 | 78.8 |
| Claude Haiku 5.5 API | 984 | 79.4 | 78.9 | 78.9 |
| DeepSeek Flash API | 1,134 | 77.8 | 78.1 | 77.7 |
| Qwen3.8-Flash-Next, reasoning low | 1,630 | 84.6 | 85.4 | 84.4 |
| Qwen3.8-27B, reasoning low | 2,905 | 87.5 | 87.5 | 87.1 |
| DeepSeek V4.1 Flash, reasoning low | 3,004 | 85.1 | 86.5 | 85.8 |
| Qwen3.6-35B-A3B, reasoning | 4,779 | 83.6 | 82.8 | 82.7 |
| Gemma 4 31B, reasoning | 5,452 | 87.1 | 86.8 | 86.8 |
| Gemma 4 26B-A4B, reasoning | 7,533 | 85.6 | 86.4 | 86.0 |
| Qwen3.5-122B-A10B, reasoning | 11,475 | 81.8 | 81.9 | 81.8 |

*The wait is the total time of recognition plus revision on the M4. Qwen3.5-122B-A10B ran out of its 16,384-token reasoning budget seven times without writing any answer; those replies were scored as empty text.*

The figure shows how each model changes from reasoning off to reasoning on.

<p align="center">
  <img src="images/voxt-revision-reasoning.svg" alt="Score and wait for seven open models with reasoning off and on, one row per model. Gemma 4 31B with reasoning off scores highest, 89.5 with a 0.68 s wait; with reasoning on, each model's wait grows by 1.0 to 10.9 s and its score changes by between −2.6 and +8.2 points, and none passes Gemma 4 31B with reasoning off." width="75%">
</p>

*Scores are the mean of the three judges.*

Each row in the figure is one model, with score on the left and wait on the right; the blue and yellow dots are the results with reasoning off and on. Gemma 4 31B with reasoning off scored 89.1–89.8 across the three judges, the highest in this test, with a median wait of 0.68 seconds, and no model passed it after reasoning was turned on.

Of the seven models that can be compared in pairs, four gained 4.2–8.2 points with reasoning on, and the median wait of all seven grew by 1.0–10.9 seconds.

#### API models

We compared API models in two groups. The first is Claude Haiku 5.5 against Sonnet 5.5, in a session replay of 150 utterances with reasoning off, scored by Sonnet 5.5.

| Metric | Haiku 5.5 | Sonnet 5.5 |
|---|---:|---:|
| p50 from stop to insertion, ms | 800 | 1,435 |
| First token, ms | 526 | 699 |
| Score | 74.2 | 76.6 |

Sonnet scored 2.4 points higher (−0.4 to 5.4) and waited 670 ms longer. The judge was also Sonnet; with Haiku as the judge the difference was +1.1.

The second group is Haiku 5.5 against the DeepSeek Flash API, in a session replay of set C.

| Configuration | Score | p50, ms |
|---|---:|---:|
| ASR only | 46.1 | 508 |
| Haiku | 80.4 | 879 |
| DeepSeek | 76.6 | 1,274 |

Haiku scored 3.9 points higher and also waited less: its first token took 496 ms, against about 774 ms for DeepSeek.

### 5.6 How much time prefill and generation each take

After speculative revision, long recordings still wait after stop. Can that wait be moved into the time the user is still speaking? The first idea that comes to mind: while the user speaks, the app keeps sending the growing transcript to the revision model so the server caches the computation for the prompt; when the user presses stop, it sends the real revision request, by which time most of the prefill is done, and the wait should be shorter.

But that can shorten only part of the wait. The wait is roughly the time to first token plus the number of remaining tokens times the time to generate each. Prefill only affects the first term. For a long dictation almost all of the wait is in the second: revision has to write the whole text out again. Take a five-minute dictation: with a full request sent after stop, the first token arrives in 0.13 seconds, and the next 6.73 seconds go to generating 938 tokens. Even if the first token took no time at all, that would save only 0.13 seconds.

To check this reasoning, we joined AASR-Bench spoken transcripts of the same language into three groups of about 30 seconds, 5 minutes and 40 minutes, 30 in each group, and replayed each at the pace of the original recordings. The revision model was DeepSeek V4.1 Flash. Timing runs from the moment the final transcript is ready to the last revision token, and excludes recognition and network time. Scoring was done by a hosted DeepSeek V4.1 Flash under the official rules.

The replay compared the following strategies. Let $`Q_1, \dots, Q_n`$ be the transcript pieces in the order spoken and $`A_k`$ the revision of piece $`k`$. Every request carries the instructions. **Naive** is the most direct: after speech ends, send the whole transcript and wait for the model to finish writing. **Prefill 0** and **Prefill 1** are the idea above: during speech, send the transcript so far each time, asking for zero and one output token respectively, both to keep the growing input in the prefix cache, then send the full request after stop. **Naive chunking** revises each chunk separately during speech and handles only the last chunk after stop. **Turn-based revision** also revises during speech, but each request also carries the original text and revision of the earlier pieces, so the model can see the context.

The table lists what each strategy does during speech and after stop, and the cost for one five-minute dictation.

| Strategy | During speech, for each $`k<n`$ | After stop | Requests | Input tokens | Tokens still to write after stop |
|---|---|---|---:|---:|---:|
| Naive | – | $`Q_1\dots Q_n \to A`$ | 1 | 1,952 | 938 |
| Prefill 0 | $`Q_1\dots Q_k \to`$ no output | $`Q_1\dots Q_n \to A`$ | 52 | 73,910 | 943 |
| Prefill 1 | $`Q_1\dots Q_k \to`$ one token | $`Q_1\dots Q_n \to A`$ | 52 | 73,910 | 943 |
| Naive chunking | $`Q_k \to A_k`$ | $`Q_n \to A_n`$ | 52 | 45,521 | 16 |
| Turn-based revision | $`Q_1A_1\dots Q_k \to A_k`$ | $`Q_1A_1\dots Q_n \to A_n`$ | 11 | 22,839 | 30 |

*Median cost per five-minute dictation. Chunks are 6 seconds for prefill and naive chunking, and 30 seconds for turn-based revision.*

Prefill reads the input ahead of time, but the number of tokens to write after stop does not go down at all. Chunking and turn-based revision move the output itself into the time of speech, leaving only a dozen to thirty tokens after stop. The difference shows up directly in the wait. The table gives the wait after stop for dictations of the three lengths:

| Strategy | 30-second dictations | 5-minute dictations | 40-minute dictations |
|---|---:|---:|---:|
| Naive | 0.92 | 6.86 | 52.55 |
| Prefill 0 | 0.90 | 6.88 | 52.70 |
| Prefill 1 | 0.89 | 6.67 | 52.68 |
| Naive chunking, 6 s | 0.22 | 0.24 | 0.22 |
| Naive chunking, sentence end | 0.81 | 0.70 | 0.74 |
| Naive chunking, 30 s | 0.29 | 0.32 | 0.35 |
| Turn-based revision, 30 s | 0.30 | 0.34 | 0.38 |

*Median wait from stop until the revision is complete, in seconds, with 30 dictations per cell. “Sentence end” joins 6-second chunks up to the end of a sentence, to at most 60 seconds.*

The waits for Prefill 0 and Prefill 1 are almost the same as naive: 6.88 and 6.67 seconds against 6.86 at five minutes, and 52.70 and 52.68 seconds against 52.55 at 40 minutes. Prefill 0 brought the first token forward by 6 ms and left the total wait almost unchanged. At 40 minutes, the first token accounts for only 0.38 seconds of the 52.55-second median wait. What actually shortens the wait is the last four rows: naive chunking and turn-based revision have already revised the earlier chunks during speech, and after stop only the last chunk is left. So however long the dictation, their wait stays under a second, while naive waits 6.86 seconds on a five-minute dictation and 52.55 seconds on a 40-minute one.

Prefill is not entirely useless; it just takes a very long prompt to matter. Without a cache, DeepSeek V4.1 Flash's first token takes 88 ms at 1.8k prompt tokens and 848 ms at 32k, and 86–121 ms after prefill. So at 32k tokens prefill saves at most 730 ms, while the pieces Voxt actually sends are about 1.1k tokens and save only 0–12 ms. The difference becomes measurable only beyond about 4k tokens, by which point decode already takes tens of seconds.

The cache also has its own granularity. A prompt cache is reused in pages and cannot reuse just the few extra tokens. Across the 56 prompt lengths we tested on DeepSeek V4.1 Flash (981–2,845 tokens), a request with $`p`$ tokens caches $`256\lfloor (p-128)/256 \rfloor`$ of them. In other words, a new request that adds fewer than 256 tokens usually does not cross the next cache page boundary.

As for scores, the results on the same dictations are:

| Strategy | 30-second dictations | 5-minute dictations | 40-minute dictations |
|---|---:|---:|---:|
| Unrevised | 43.8 | 44.7 | 45.2 |
| Naive | 76.7 | 66.7 | 70.1 |
| Prefill 0 | 77.7 | 67.2 | 69.2 |
| Prefill 1 | 76.1 | 68.2 | 69.6 |
| Naive chunking, 6 s | 63.1 | 61.0 | 63.0 |
| Naive chunking, sentence end | 76.9 | 69.6 | 69.5 |
| Naive chunking, 30 s | 72.8 | 66.9 | 69.2 |
| Turn-based revision, 30 s | 75.5 | 70.5 | 71.7 |

*Scored by DeepSeek V4.1 Flash under the official rules, with 30 dictations per cell.*

6-second chunks are too short and score 5.7–13.6 points below naive. Turn-based revision is 1.2 points below naive on 30-second dictations and 3.8 and 1.6 points above it on five-minute and 40-minute ones.

So with the prompt cache filled ahead of time, the work of generating the revision is still left until after stop. Only turn-based revision, which also generates the output for the earlier pieces during the recording, shortens the wait after stop. We chose turn-based revision in the end, as the balance of quality and speed.

### 5.7 Where to cut, and what context to give

To save time by generating output during speech, we have to decide where to cut. During speech the revision model can only work on the pieces that exist at that moment, and where each cut falls determines what each request can see.

An example. Suppose the user dictates: “Let's meet on Tuesday, no, make it Wednesday afternoon.” If the cut falls right after “no,” the first request sees only “Let's meet on Tuesday, no” and the second only “make it Wednesday afternoon.” Each request gets half a sentence: the first half has a “no” but nothing to say what is being changed; the second is a bare “make it Wednesday afternoon,” and the model cannot tell whether it is a new arrangement or a correction to something said earlier. The cut has split the self-correction in two.

We tested several ways of cutting and of supplying context. The results follow.

Where the cut falls matters more than how the instructions are written. Carrying the unfinished sentence at the end of each 30-second chunk over to the next raised naive chunking from 72.8 to 77.4 (30-second dictations) and from 66.9 to 71.5 (5 minutes). Turn-based revision on the same cuts scored 78.7 and 73.8, which is 2.0 and 7.1 above naive, with waits of 0.36 and 0.40 seconds. Overlapping neighboring chunks did not help, and passing the preceding raw transcript as context actually lowered the 30-second score to 68.9.

In Voxt, pieces are cut by the recognition model at pauses, about one every 13 seconds. We replayed the app's requests on 36 recordings longer than 44 seconds, against the build shipped at the time, which revised each piece separately once a recording passed 60 seconds. Making each recognized piece one turn of a single conversation scored 4.2 points above the shipped build; cutting by sentence scored 2.6–6.1 points below, and accumulating to 60 seconds before sending halved the gain. But dictations of 25–46 seconds lost 3.6 points if they too used a multi-turn conversation from the first piece. So Voxt **starts the multi-turn conversation only from 45 seconds, and leaves shorter dictations as they were**. On the 36 recordings this scores 2.9 points above the shipped build (0.8 to 5.1), with the same median wait of 0.47 seconds.

Cutting also raises the score on long recordings. On recordings of 44–118 seconds, one whole request after stop scored 3.6 points lower (−5.5 to −1.8) than the same text cut into parts of at most 300 words. The difference comes from the filter and rephrase questions: as the request gets longer, the model keeps more of what it should have removed, such as the first half of a self-correction and fillers. The figure groups recordings by the length of the whole transcript and counts the markers of this kind left in the output.

<p align="center">
  <img src="images/voxt-revision-copying.svg" alt="Share of self-correction and filler markers left in the output, grouped by the length of the whole transcript. One request after stop: 8% left under 200 characters, 17% at 200-400 characters, 25% at 400-1,600 characters and 36% above 1,600 characters. One request per recognized piece: 6%, 13%, 10% and 23%." width="65%">
</p>

*Self-correction and filler markers kept in the output, grouped by the length of the whole transcript (marker counts in parentheses), real recordings.*

Both groups rise overall as the transcript gets longer, which shows that the longer the transcript, the more readily the model copies it as is. But the group with one request after stop is higher: in the longest group (over 1,600 characters) 36% is left, against only 23% with one request per piece. When the cut yields a single part, the score is the same as for the whole request, so the gap appears mainly when requests are longer.

### 5.8 Do the conclusions change with the judge?

The recording experiments in section 5.7 used DeepSeek V4.1 Flash both to revise and to score. To check whether a model scoring its own work favors one strategy, we rescored with Claude Fable 5.2 at high reasoning effort under the official rules.

| Conclusion | DeepSeek V4.1 Flash | Claude Fable 5.2 |
|---|---|---|
| Conversation from 45 s minus the shipped build, 36 recordings (no dictionary / 30 / 463 terms) | +3.2 / +3.6 / +6.1 | +3.4 / +3.3 / +5.8 |
| Conversation from the first piece minus the shipped build, 34 utterances of 25–46 s | −3.6 / −5.8 / −6.6 | −4.9 / −4.4 / −5.8 |
| Best configuration of self-hosted revision models | Gemma 4 31B, reasoning off, 89.2 | Gemma 4 31B, reasoning off, 90.7 |
| Reasoning gains more than 3 points | 4 models, +4.2 to +7.9 | 4 models, +3.2 to +8.8 |

The conclusions do not change: Fable scores 1–4 points higher overall, but every difference in the table points the same way.

## 6. End to end: Voxt against other products

Section 4 moved recognition into the time of speech, and section 5 moved revision there too. The figure puts the two on one timeline, next to the serial flow from section 2.

<p align="center">
  <img src="images/voxt-timeline.svg" alt="Timeline with three lanes. Before: only recording during speech; after stop, recognition and then revision, and the user waits through both. After, short audio: a live preview during speech, a revision request at every pause, earlier requests dropped and the last one, sent before stop, used; only a check is left after stop. After, long audio: recognition finalizes pieces during speech, each finished piece is revised at once as a turn of one conversation (turn-based revision), the last turn is sent at a pause before stop (speculative revision), and only a check is left after stop. The wait is short in both." width="90%">
</p>

*Top: the original serial flow. Below it: Voxt today, with one lane for short audio and one for long audio. Recognition and revision both start during the recording, and after stop Voxt only has to check the results and process the remaining speech.*

The top lane is the flow from section 2: to the right of the stop line are two long blocks, recognition followed by revision, and neither can be skipped. In the two lanes below most of the work of both has moved to the left of the stop line, leaving only the check and one last short stretch after stop. Each part works as follows.

- **The recognition model updates the live preview about once a second.** For recordings over 60 seconds, the runtime uses Silero to find pauses in the audio and finalizes pieces there. During speech the runtime also processes the dictionary ahead of time and keeps the preview's encodings and KV cache. After stop, the final pass verifies the candidate tokens from the preview and from speculative decoding against the latest input, then decodes the remaining text.
- **A remote model can do speculative revision ahead of time.** After a half-second pause, Voxt sends the transcript so far. At stop the app compares the final transcript with the text it sent. If only punctuation, fillers or the way numbers are written changed, it reuses the reply. If only one or two short phrases differ, it can patch the earlier result. For larger changes, Voxt sends a new request.
- **With a remote model, turn-based revision starts at 45 seconds.** Voxt sends each finalized piece of transcript as a new turn of the same conversation. The model can see the earlier pieces and replies, so it can keep to the wording and corrections already made.
- **A local revision model starts after the recording stops.** That leaves the Mac's GPU to speech recognition during the recording.

To know whether this is faster than other products, the same speech has to go through several existing products and be compared on the text the user finally receives. The wait includes network time and any edits the app makes before its last insertion.

### 6.1 The products compared and the replay setup

We played the same recordings in real time through a virtual microphone to each installed app. The text editor receiving the text timestamps every change. The time from releasing the stop key to the last edit is the insertion latency. The whole experiment goes through each app's normal input and output.

The products tested were Voxt 2.1.4, VoiceInk and Wispr Flow, all installed on the same M5 Max, and Typeless, which replayed the same recordings. VoiceInk used Whisper large-v3-turbo, and we tested it with recognition alone and with a local Qwen3-4B for revision (which VoiceInk calls “enhancement”). That revision model is the same one Voxt used; Wispr Flow and Typeless use their own online services.

On the Voxt side, recognition used 8-bit Qwen3-ASR-1.7B with “Faster transcription” (speculative decoding) on, paired with 10 revision models:

- Local: Qwen3-4B and Qwen3-30B-A3B (Q4_K_M) through Ollama.
- Self-hosted with SGLang on H200 GPUs: Gemma 4 31B on two GPUs with reasoning off; GLM-5.3-Flash on four GPUs at low reasoning effort, because its reasoning cannot be turned off.
- Through APIs, with Voxt's default provider settings: GPT-6.1 Sol, Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5, plus Kimi K3.1-Pro and DeepSeek V4.1 Flash (the last two with reasoning off).

The replay used the 150 held-out AASR-Bench utterances, grouped by language.

Scoring used the AASR-Bench rubric with the official prompt and parser, judged by Gemma-4-31B-IT, GPT-6.2 Astra and Claude Fable 5.2, and we report the mean of the three.

### 6.2 Results

In the table, “Median” is the median latency from releasing the stop key to the final insertion of text, and “P95” is how long the slowest 5% of dictations wait at least. “Rubric” is the mean score of the three judges on the rubric questions, out of 100, and the two columns after it split it into Chinese and English. The table lists only a representative few; all configurations are plotted in the figure after it. The upper part of the table is Voxt in different configurations, with the revision model local, self-hosted and then through an API; the last group is other products. Bold marks the best in each column: 0.13 s and 0.21 s in the ASR-only row, and 88.04 in the Gemma 4 31B row.

| Configuration | Median, s | P95, s | Rubric | Chinese | English |
|---|---:|---:|---:|---:|---:|
| *Voxt, local* | | | | | |
| ASR only | **0.13** | **0.21** | 43.87 | 42.98 | 44.89 |
| + Qwen3-4B | 0.79 | 1.52 | 71.77 | 70.33 | 73.41 |
| *Voxt, self-hosted revision model* | | | | | |
| GLM-5.3-Flash | 0.44 | 1.17 | 82.94 | 82.97 | 82.89 |
| Gemma 4 31B | 0.60 | 1.07 | **88.04** | 88.13 | 87.94 |
| *Voxt, API revision model* | | | | | |
| Claude Haiku 5.5 | 0.77 | 1.44 | 79.13 | 80.61 | 77.43 |
| DeepSeek V4.1 Flash | 0.32 | 0.54 | 78.16 | 78.10 | 78.23 |
| *Other products* | | | | | |
| VoiceInk + Qwen3-4B | 1.98 | 2.92 | 57.87 | 49.73 | 67.11 |
| Wispr Flow | 0.69 | 1.08 | 77.06 | 74.96 | 79.44 |
| Typeless | 2.36 | 5.15 | 86.32 | 84.18 | 88.76 |

*Insertion latency is timed from the release of the stop key. Scores are out of 100 and are the mean of three judges. The test set has 150 utterances, 83 in Mandarin and 67 in English.*

The figure plots median insertion latency against score for each configuration. The points joined by the **Pareto frontier** are those for which no other point is both faster and better. For any point off the frontier, some other point is at least as good in both directions.

<p align="center">
  <img src="images/voxt-pareto.svg" alt="Rubric score against median insertion latency for each configuration. The frontier runs through Voxt with ASR only (0.13 s), Voxt with DeepSeek V4.1 Flash, Voxt with GLM-5.3-Flash, and Voxt with Gemma 4 31B (88.04 in 0.60 s). Wispr Flow lies below and to the right of the frontier, at 77.06 in 0.69 s; Typeless reaches 86.32 at 2.36 s." width="80%">
</p>

*Median insertion latency and quality of the finished text. Every point on the Pareto frontier is a Voxt configuration.*

Voxt's configurations form the frontier in this figure. From left to right, ASR only is the fastest, and the score rises step by step with DeepSeek V4.1 Flash, GLM-5.3-Flash and Gemma 4 31B, which reaches 88.04 in 0.60 s. Wispr Flow sits below and to the right of the frontier, and Typeless takes until 2.36 s to reach 86.32.

## 7. Looking back

Looking back, hiding latency was more useful than speeding things up directly. Speeding up directly means making the same computation run faster: speculative decoding and kernel optimization cut the median recognition wait from 1,502 ms to 770 ms, but every extra second of recording still added 44 ms. Hiding latency means moving the computation into the time the user is still speaking: with live-preview reuse and background decoding, the wait fell to 226 ms, and every extra second of recording adds only 2 ms. The same holds for revision. Filling the prompt cache ahead of time only brings the first token back sooner and leaves the wait almost unchanged; speculative revision, which generates ahead of time at pauses, cut the median wait from 688 ms to 358 ms, and turn-based revision makes a 40-minute dictation wait only 0.38 seconds after stop, where a whole request waits 52.55 seconds. The user feels only the stretch after stop, and the more of the work is finished during speech, the shorter that stretch is.

## 8. Code, data and reproduction

- **Voxt** is released under Apache 2.0. Source, install guide and installers are at [sglang-omni/Voxt](https://github.com/sgl-project/sglang-omni/tree/main/Voxt). The project started as VoxtMini (931 GitHub stars) and later moved into SGLang Omni (2,007 stars). As of December 4, 2026, its 102 stable releases had 5,464 installer and update downloads in total. Qwen3-ASR and the draft model used by “Faster transcription” are downloaded by the app from Hugging Face as MLX conversions under their original licenses.
- **Native recognition service:** [`sglang_omni_mlx/native`](https://github.com/sgl-project/sglang-omni/tree/main/sglang_omni_mlx/native).
- **DFlash draft models** are available for [Qwen3-ASR-1.7B](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-1.7B-dflash) and [Qwen3-ASR-0.6B](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-0.6B-dflash). The training method is described in the [companion post](../speculative-decoding/spec-decode-speech.md).
- **Pull requests**, in the order they appear in the post:

| PR | Change |
|---|---|
| [#3285](https://github.com/sgl-project/sglang-omni/pull/3285) | DFlash speculative decoding for Qwen3-ASR on the native runtime |
| [#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190) | The native runtime stack: a pinned MLX with two patches, window reuse across refreshes, MLX's fused ops, queued decode, quantization at load, FP16 encoder |
| [#4589](https://github.com/sgl-project/sglang-omni/pull/4589) | The final pass reuses the live preview's audio, KV and text |
| [#4593](https://github.com/sgl-project/sglang-omni/pull/4593) | The final pass after pieces reuses the session's windows and dictionary |
| [#4747](https://github.com/sgl-project/sglang-omni/pull/4747) | Background decoding and guess resynchronization; Anthropic's Messages API with optional prompt caching |
| [#5072](https://github.com/sgl-project/sglang-omni/pull/5072) | After a cut, background decoding restarts from the cut point |
| [#4592](https://github.com/sgl-project/sglang-omni/pull/4592) | Revision while the user speaks, first version |
| [#4618](https://github.com/sgl-project/sglang-omni/pull/4618) | Speculative revision: ask at pauses, reuse at stop |
| [#4674](https://github.com/sgl-project/sglang-omni/pull/4674) | The revision prompt names fillers, repetitions, self-corrections and numbers |
| [#4950](https://github.com/sgl-project/sglang-omni/pull/4950) | Long dictations are revised as one conversation from 45 s |
