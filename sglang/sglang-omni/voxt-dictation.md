# Voxt: Extending the Quality-Latency Frontier of Speech Dictation

As large models take on more complex tasks, delivering rich context to machines is becoming a primary bottleneck in daily work. Specifying architecture constraints for a coding agent, writing a code review, or capturing an emerging design all require transferring large blocks of background information—far beyond typing a few search keywords. Speaking naturally produces two to three hundred words per minute and lets ideas unfold continuously, whereas a keyboard forces thoughts to be compressed into polished prose and entered at finger speed.

Automatic speech recognition (ASR) has long been accurate, yet most people still avoid voice input for everyday writing. Spoken expression and written text differ inherently. Utterances arrive as noisy drafts filled with pauses, fillers, repetitions, and mid-sentence self-corrections: saying “Move the review to Tuesday, sorry, Thursday” is completely natural, while the intended message is simply “Move the review to Thursday.” Traditional voice input tools stop at verbatim transcription. On AASR-Bench, even highly accurate verbatim transcripts score only 40–47 out of 100, pushing the cleanup work back onto the user. If that is all voice input can deliver, most users quickly return to the keyboard.

LLMs make it possible for the first time to compile noisy speech into clean written text in real time, turning voice into a higher-bandwidth input layer than the keyboard. Running ASR and LLM revision serially after recording stops, however, creates a clear tension: both models wait for the stop key before processing the entire recording, so longer recordings require more time to recognize and more time to rewrite, scaling the wait linearly as $O(T)$. Voice is most valuable for long, complex thoughts, yet a serial pipeline penalizes longer speech with longer waits.

[Voxt](https://github.com/sgl-project/sglang-omni/tree/main/Voxt) is an open-source macOS voice agent built on [SGLang Omni](https://github.com/sgl-project/sglang-omni), providing three core modes: speech transcription (dictation), any-to-any translation, and voice-driven rewriting. This post focuses on the most latency-sensitive path among them: dictation. After pushing on-device inference close to Apple Silicon's hardware limits, we arrived at a more fundamental systems conclusion: **making a single pass faster never eliminates linear waits; only by turning the speaking interval itself into a parallel compute window—finishing recognition and revision before the user hits stop—does post-stop latency drop to a constant $O(1)$.**

- **Speech recognition:** On an M4, median wait after stop fell from 1,502 ms to **226 ms**, adding just **2 ms** per extra second of speech; even a continuous 20-minute dictation waits only **0.23 s**.
- **LLM revision:** With self-hosted DeepSeek V4.1 Flash, in-speech speculative generation and multi-turn incremental revision cut median wait from 688 ms to **358 ms** on short dictations, and from 52.55 s to **0.38 s** on 40-minute dictations.
- **End to end:** On an M5 Max, Voxt waits **0.13 s** for recognition alone, reaches 71.77 in **0.79 s** with locally deployed Qwen3-4B, 78.16 in **0.32 s** with the DeepSeek V4.1 Flash API, and **88.04** in **0.60 s** with self-hosted Gemma 4 31B, forming the entire quality–latency Pareto frontier.

[![Voxt Demo Video](https://img.youtube.com/vi/i5sfg2a4fuk/hqdefault.jpg)](https://youtu.be/i5sfg2a4fuk)


## Problem Scope: Decoupled Pipeline and Linear Wait

In theory, a native end-to-end audio language model could map raw audio directly to the target text while preserving acoustic cues such as stress, pauses, and intonation. In practice, laptop unified memory and compute cannot host a model that simultaneously delivers strong acoustic perception and disciplined text editing, while streaming every second of raw audio to the cloud rules out workflows that require voice data to remain local. Moreover, on-device speech models and general-purpose LLMs evolve on independent schedules; tying both into a single closed black box strips users of model choice and control over data boundaries.

Voxt therefore decouples dictation into two independently replaceable stages: **recognition** and **revision**. Recognition runs locally on macOS by default via SGLang Omni's standalone C++ runtime (supporting more than ten models including Qwen3-ASR, MOSS-Transcribe-Diarize, and Whisper), with options for built-in macOS dictation or remote services. Transcripts are then revised through a unified interface (OpenAI-compatible APIs or the Anthropic Messages API) backed by either a local model or a cloud LLM. Users can keep both stages on-device for fully offline operation, or pair local recognition with a remote LLM so that only transcripts—never raw audio—leave the machine.

<p align="center">
  <img src="images/voxt-overview.svg" alt="Overview of Voxt as an open-source macOS voice agent built on SGLang Omni: live speech or selected text from any macOS app goes into on-device ASR and a pluggable LLM, which start working while you speak and serve Transcribe, Translate, and Rewrite." width="92%">
</p>

*Voxt overview: on-device ASR and a pluggable LLM, shared by Transcribe, Translate, and Rewrite. This post covers the dictation path, where latency matters most.*

Initially, this pipeline was strictly serial: the app only recorded while the user spoke, then ran full audio encoding, prefill, and decoding after stop, followed by a full-text LLM rewrite. Ordinary dictations waited more than two seconds, and long recordings waited tens of seconds. Moving the bulk of both stages into speech time leaves only verification and a short tail after stop:

<p align="center">
  <img src="images/voxt-timeline.svg" alt="Timeline with three lanes. Before: only recording during speech; after stop, recognition and then revision, waiting O(T). After, short audio: live preview during speech with pause-triggered speculative revision, leaving only a quick check and reuse/patch after stop. After, long audio: finalized pieces trigger turn-based revision in one shared conversation, followed by speculative tail revision and a quick check after stop, keeping wait O(1)." width="90%">
</p>

*Top: the original serial pipeline. Bottom: Voxt today for short and long audio. Most recognition and revision work completes before the stop line.*

All experiments below use **AASR-Bench** (introduced by AgenticASR) as the benchmark. It contains 917 Mandarin and English utterances, each paired with a target text and a four-part rubric (content preservation, disfluency removal/*filter*, formatting such as numbers and punctuation, and appropriate rephrasing), scored out of 100 by an LLM judge. Formal comparisons use 150 held-out test utterances; long dictations concatenate same-language utterances while preserving their original rubrics. Every latency metric starts when the stop key is pressed and ends at one of three points: **insertion latency** (until the last write into the editor, used for product comparisons), **wait for the final transcript** (recognition experiments), and **wait for the revised text** (last revision token, used in revision replays). Because revising the same input twice exhibits natural variance, differences below roughly 3 points are treated as noise.

## Speech Recognition: From Per-Step Speedup to Computation Reuse

Faced with a slow on-device recognition pipeline, the natural instinct is to make inference itself faster. We pushed that route close to Apple Silicon's hardware ceiling, yet it was in-speech computation reuse and background decoding that actually flattened the latency curve. The table below summarizes the cumulative gains on one M4 using 8-bit Qwen3-ASR-1.7B, with each row adding one optimization to the row above:

| Runtime (cumulative) | PR | Median | P95 | Long recordings (24, 44–118 s) | Extra wait from 463 dictionary terms |
|---|---|---:|---:|---:|---:|
| Plain decoding | before [#4181](https://github.com/sgl-project/sglang-omni/pull/4181) | 1,502 | 3,377 | 2,757 | 2,333 |
| + speculative decoding (DFlash) | [#3285](https://github.com/sgl-project/sglang-omni/pull/3285) | 915 | 1,950 | 1,316 | 2,369 |
| + native kernel stack | [#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190) | 770 | 1,457 | 949 | 2,313 |
| + preview reuse | [#4589](https://github.com/sgl-project/sglang-omni/pull/4589) | 354 | 1,023 | 944 | 472 |
| + piece reuse | [#4593](https://github.com/sgl-project/sglang-omni/pull/4593) | 341 | 913 | 623 | 165 |
| + background decoding & realignment | [#4747](https://github.com/sgl-project/sglang-omni/pull/4747), [#5072](https://github.com/sgl-project/sglang-omni/pull/5072) | **226** | **365** | **234** | **53** |
| Reduction | | −85% | −89% | −92% | −98% |

*All waits in milliseconds. Unless noted, results cover the 150 test utterances. The dictionary column measures mean extra wait across 20 recordings after adding 463 synthetic terms as recognition hints. The final row simulates revision being enabled (piece finalization starting around 20 s) without calling a revision model.*

<p align="center">
  <img src="images/voxt-runtime-length.svg" alt="Median wait from stop to the final transcript across five bins of recording length from 6 to 35 seconds. Plain decoding grows from 0.67 s to 3.80 s (+109 ms/s); speculative decoding reduces the slope to +57 ms/s; preview reuse to +26 ms/s; background decoding flattens it to +2 ms/s." width="72%">
</p>

*Median wait to final transcript by recording length: per-step acceleration lowers the slope, while preview reuse and background decoding make the curve nearly flat.*

### Limits of Per-Step Acceleration

The first three changes focus on shortening a single complete recognition pass.

First came process isolation and a runtime rewrite. Voxt 1.x ran MLX Audio Swift inside the application process; we moved inference out into a standalone C++ service ([#2577](https://github.com/sgl-project/sglang-omni/pull/2577)). On a 24 GB M5 running 4-bit Qwen3-ASR-0.6B, median latency dropped by 42%, 43%, and 65% across short, medium, and long clips (2–78 s, with long clips falling from 3,282 ms to 1,147 ms), throughput rose from 22.0 to 51.2 seconds of audio per second, and peak memory dropped from 4.24 GB to 2.32 GB because the C++ service immediately returns freed MLX buffers after each request and can be shut down when idle to reclaim all model memory.

Next was memory bandwidth during autoregressive decoding. Qwen3-ASR processes audio in three steps: an audio encoder converts log-mel features in 8-second windows, the decoder prefills all audio tokens plus the prompt (~14 tokens per second of audio), and decoding emits text token by token. Every decoded token reads the full decoder weights from memory—roughly 1.40 GB per step for 6-bit 1.7B, which at the M4's 98.2 GB/s peak read bandwidth imposes a floor of 14.3 ms per token. In [#3285](https://github.com/sgl-project/sglang-omni/pull/3285), we implemented DFlash speculative decoding (training details in the [companion post](../speculative-decoding/spec-decode-speech.md)): a lightweight draft model trained on 1,600 hours of English, Mandarin, and Japanese transcripts reads selected hidden states from the recognition model and proposes 7 candidate tokens at once. The target model verifies the anchor plus 7 candidates as an 8-token block in a single forward pass. Because verifying 8 tokens reads the same weight volume as generating 1 token, verification takes roughly the same time as generation while confirming an average of 5.5 tokens per round. On an M5, 8-bit 1.7B decode throughput jumped from 57 to 189 tok/s (3.3×); on the M4, median wait across the 150 test utterances fell from 1,502 ms to 915 ms.

We then merged a native kernel stack covering an FP16 audio encoder, MLX fused ops, and queued decoding ([#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190), lowering median wait to 770 ms) and also built custom Metal and NAX kernels on an experimental branch that sped up recognition inference by a further 1.31×–1.47× on M5 Pro (see [Appendix](#appendix-apple-silicon-hardware-notes-and-reproduction)). Yet approaching hardware limits exposed clear ceilings: 1.7B decoding already saturated ~90% of bandwidth, while the smaller 0.6B model on the larger M5 Max GPU was bottlenecked by ~148 serialized GPU dispatches per step. Meanwhile, encoding and prefill already accounted for nearly half of total corpus time (115 of 250 s across 392 CI clips), and configuring 463 ASR dictionary terms caused prefill with the dictionary to add ~2.3 s of wait per dictation, cutting speculative decoding's end-to-end speedup from 1.76× to 1.27×. As long as the entire recording had to be reprocessed after stop, each extra second of speech still added 44 ms of wait. Because single-pass optimization cannot escape $O(T)$ complexity, those hardware-specific custom Metal kernels remained on the experimental branch rather than merging into main.

### In-Speech Computation Reuse and Background Decoding

Breaking linear scaling requires reusing work already performed while the user speaks. Voxt refreshes a live preview roughly once per second, meaning the model has already encoded and decoded most of the recording before stop is pressed. Earlier versions discarded that state and started over. We bridged live speech into the final pass in three steps:

<p align="center">
  <img src="images/voxt-reuse.svg" alt="Work at stop for a 30-second recording. Without reuse, the final pass re-encodes, prefills, and decodes all 30 s. With preview reuse, the first three complete 8-second windows reuse encoder rows and KV cache, preview text is verified as candidates, dictionary hints are prefilled in the background, and only the 24-30 s tail is computed from scratch." width="85%">
</p>

*A 30-second recording at stop: the first three complete 8-second windows reuse encoder outputs and KV cache from the live preview, preview text enters as verification candidates, and only the final partial window runs from scratch.*

1. **Reusing complete windows, candidate text, and dictionary prefill ([#4589](https://github.com/sgl-project/sglang-omni/pull/4589)).** Audio encoder attention is confined within independent 8-second windows; as long as each refresh verifies that log-mel features are unchanged, completed windows directly reuse their encoder rows and KV cache. Meanwhile, the live preview is passed as `guessed_text` for batched greedy verification during final prefill, and dictionary prompts are prefilled into KV cache in 256-token background chunks during speech. This single step cut median wait from 770 ms to 354 ms, and cut 463-term dictionary overhead from 2,313 ms to 472 ms.
2. **Aligning cached windows after piece cuts ([#4593](https://github.com/sgl-project/sglang-omni/pull/4593)).** On longer recordings, the runtime finalizes earlier stretches at pauses detected by Silero so the final pass only handles the trailing remainder. Previously, live-session windows were indexed from recording start rather than the last cut, invalidating the cache and leaving 463-term tails at 3.6 s. Adding a `final_start {start_sample}` message preserves dictionary KV while re-anchoring 8-second windows from each cut point, lowering dictionary-heavy tail latency across eight 64–77 s recordings from 3,618 ms to 879 ms (4.12×).
3. **Post-mismatch realignment and background decoding ([#4747](https://github.com/sgl-project/sglang-omni/pull/4747), [#5072](https://github.com/sgl-project/sglang-omni/pull/5072)).** Candidate verification previously stopped at the first mismatch—a single wrong comma mid-sentence discarded dozens of matching words after it. Across 917 transcripts, prefix-only matching covered just 29% of long recordings; re-anchoring after a mismatch on the last two confirmed tokens lifted coverage to 96–97% across every length group. Finally, a background worker copies the prefilled session state every 8 seconds to pre-decode the active piece; after stop, the final pass drops the last four unstable tokens, verifies against the latest preview, and decodes only the final few words.

We verified long-recording scaling on 12 concatenated Mandarin and English recordings lasting 5 to 20 minutes:

| Recording length | Plain decoding (ms) | WER / CER (%) | Accelerated build (ms) | WER / CER (%) |
|---|---:|---:|---:|---:|
| 5 min | 1,382 | 6.31 / 4.83 | **202** | 5.80 / 4.49 |
| 10 min | 1,818 | 7.32 / 4.34 | **239** | 4.66 / 4.18 |
| 20 min | 2,212 | 6.42 / 4.18 | **227** | 4.69 / 4.06 |

*Median wait and error rates. The accelerated build corresponds to the final row of the cumulative table above (simulating revision enabled).*

Fitting median wait (in milliseconds) against total length $T$ and trailing unfinalized audio $r$ (in seconds) gives:

$$
w_{\text{plain}} \approx \begin{cases} 37 + 104.9\,T & \text{no pieces} \\ 258 + 97.3\,r & \text{with pieces} \end{cases}
\qquad
w_{\text{fast}} \approx \begin{cases} 192 + 2.7\,T & \text{no pieces} \\ 188 + 4.0\,r & \text{with pieces} \end{cases}
$$

The accelerated build cuts plain decoding's ~100 ms/s slope down to just 2.7 ms/s. Whether the user speaks for one minute or twenty, post-stop recognition wait stays near 0.2 s with no loss in accuracy.

## LLM Revision: Speculative Generation and Quality Trade-offs

Once recognition drops to ~0.2 s, LLM revision dominates end-to-end wait. Unlike ASR, which compresses long audio into short text, revision is nearly a 1:1 rewrite: the model must generate roughly as many output tokens as the transcript contains. Addressing this workload required solving four tightly coupled problems: in-speech generation, long-form segmentation, prompt design, and model selection.

### Why Prefill Caching Cannot Solve Long-Dictation Latency

Total revision wait is approximately time to first token (TTFT) plus autoregressive decoding time:

$$
t_{\text{total}} \approx t_{\text{TTFT}} + L \cdot t_{\text{dec}}
$$

On short dictations, TTFT accounts for more than half the wait (on Claude Haiku 5.5, median TTFT is 548 ms out of ~900 ms). As recordings grow, however, output length $L$ scales with recording duration and decoding consumes nearly the entire budget. On self-hosted DeepSeek V4.1 Flash, a 5-minute dictation reaches its first token in 0.13 s and spends the next 6.73 s generating 938 tokens; at 40 minutes, TTFT is just 0.38 s out of a 52.55 s median wait.

This explains why warming the prompt cache—effective in long-context QA and RAG—barely helps long dictation: even zeroing TTFT saves under 2% on a 5-minute dictation because all 938 output tokens still have to be generated after stop. Comparing repeated in-speech prefill (`Prefill 0`) against in-speech generation across 30-second, 5-minute, and 40-minute concatenated dictations (30 per cell) confirms this directly:

| Strategy | Wait after stop: 30 s / 5 min / 40 min (s) | Score: 30 s / 5 min / 40 min | Tokens left to write (5 min) |
|---|---:|---:|---:|
| Unrevised | – | 43.8 / 44.7 / 45.2 | – |
| Naive full request | 0.92 / 6.86 / 52.55 | 76.7 / 66.7 / 70.1 | 938 |
| In-speech Prefill 0 (6 s) | 0.90 / 6.88 / 52.70 | 77.7 / 67.2 / 69.2 | 943 |
| Naive chunking (6 s) | 0.22 / 0.24 / 0.22 | 63.1 / 61.0 / 63.0 | 16 |
| Naive chunking (30 s) | 0.29 / 0.32 / 0.35 | 72.8 / 66.9 / 69.2 | – |
| **Turn-based revision (30 s)** | **0.30 / 0.34 / 0.38** | **75.5 / 70.5 / 71.7** | **30** |

*Self-hosted DeepSeek V4.1 Flash, excluding recognition and network time, scored under official AASR-Bench rules (30 dictations per cell).*

We therefore split in-speech generation into two regimes by length. For short dictations on remote models, Voxt runs **speculative revision** ([#4618](https://github.com/sgl-project/sglang-omni/pull/4618)): whenever voice activity detection (VAD) sees a 0.5-second pause, Voxt sends the transcript so far to the LLM and caches the reply. The silence threshold trades request volume against latency: firing on every live update lowers wait to 396 ms at 16.5 requests per recording, and 0.15 s takes 3.3 requests (490 ms); 0.5 s balances request overhead and head start. After stop, Voxt compares the final transcript against the text sent and takes one of three branches:

<p align="center">
  <img src="images/voxt-speculative.svg" alt="Speculative revision flow. At a 0.5 s pause detected by VAD, Voxt sends the transcript so far and caches the reply. At stop, the cached reply and final transcript enter a diff check that branches into using the cached reply, patching 1-2 short spans in place, or re-requesting the LLM." width="85%">
</p>

*Speculative revision: generate ahead of time at 0.5 s pauses, then use the cached reply, patch it in place, or re-request based on the final transcript diff.*

When the final transcript and sent text differ by only one or two short spans (at most three words per side within a 60-word window), the client patches the cached reply directly with the corresponding words from the final transcript. Across 71 real diff pairs, 58 were reused, and 11 of 17 patched outputs matched a fresh request word for word (compared with 14 of 17 when repeating the same fresh request twice). Across 150 replayed real recordings, speculative revision cut median wait from **688 ms to 358 ms** with score changes well inside measurement noise.

### Segmentation Boundaries and Copy-Through Degradation

Past one minute, even a single speculative full-text request waits over a second to regenerate the entire passage (median 1,015 ms for 44–118 s recordings and 2,121 ms at 2.3–5 minutes). Keeping long dictations sub-second requires revising finalized pieces incrementally during speech.

The main hazard of segmentation is slicing a self-correction across a boundary. If a user says “Let's meet on Tuesday, no, make it Wednesday afternoon” and the cut falls right after “no,” the first request sees “Let's meet on Tuesday, no” without knowing the replacement, while the second sees an isolated “make it Wednesday afternoon” with no sign that it overrides Tuesday. On 14 constructed cross-seam dictations (3 samples each, 15 cross-seam self-corrections), parallel independent splitting failed almost completely (0–1/15 versus 15/15 for a whole request) on both Claude Haiku 5.5 and Sonnet 5.5, confirming a structural limitation; adding a `<redo>` instruction in a multi-turn conversation recovered 6/15. Carrying earlier raw pieces and revisions in one shared conversation (**turn-based revision**) and deferring incomplete trailing sentences to the next 30-second chunk lifted scores to 78.7 (30 s) and 73.8 (5 min)—beating naive whole requests by 2.0 and 7.1 points.

In live Voxt sessions, the recognizer splits at natural pauses roughly every 13 seconds. On 36 recordings longer than 44 seconds, turning each recognized piece into one turn of a single conversation scored 4.2 points higher than revising pieces independently; however, applying multi-turn splitting from the first piece on shorter 25–46 s dictations lost 3.6 points. Voxt therefore enables turn-based revision starting at **45 seconds** ([#4950](https://github.com/sgl-project/sglang-omni/pull/4950)), gaining 2.9 points over independent piece revision on long recordings at the same 0.47 s median wait.

Segmentation also yielded an unexpected quality gain: **the longer a single revision request gets, the more readily LLMs copy spoken clutter through verbatim instead of cleaning it.** On 44–118 s recordings, one whole request after stop scored 3.6 points below splitting into chunks under 300 words. Above 1,600 characters, whole requests left 36% of self-correction and filler markers intact, compared with 23% when revising per recognized piece. Turn-based segmentation thus cut 40-minute wait from 52.55 s to 0.38 s while curbing long-text copy-through degradation.

<p align="center">
  <img src="images/voxt-revision-copying.svg" alt="Share of self-correction and filler markers left in output grouped by transcript length. One whole request after stop rises from 8% under 200 characters to 36% above 1,600 characters, whereas per-piece requests stay between 6% and 23%." width="66%">
</p>

*Self-correction and filler markers remaining in outputs by transcript length: the longer a single request, the more of them it copies through; per-piece revision cuts that.*

### Prompt Design: Rules and Demonstrations

The default system prompt enforces a clear boundary: treat the input strictly as text to edit, never answer or execute spoken instructions inside it, and preserve the speaker's language and wording wherever no change is needed. Inspecting failure cases revealed four recurring errors: retaining thinking-aloud fillers (“let me think,” “like”), leaving self-correction cues alongside the withdrawn wording, preserving repeated phrases as emphasis, and writing spoken dates, amounts, and times as words instead of digits. Adding explicit rules for these four patterns plus Chinese character composition ([#4674](https://github.com/sgl-project/sglang-omni/pull/4674)), paired with one end-to-end demonstration, produced a sharp jump:

```text
<input>
Um, can you send the, uh, the weekly report to Tom, sorry, I mean to Anna, before five? I need it before five, I really, I really need it before five.
</input>

<output>
Can you send the weekly report to Anna before 5? I really need it before 5.
</output>
```

On 150 unseen test utterances, this update lifted Claude Haiku 5.5 from 74.7 to **80.6 (+5.9 points, filter +14.8)** and DeepSeek Flash API from 70.0 to **79.2 (+9.2 points)** at a cost of just 247 input tokens and no measurable latency penalty. Pushing further in either direction proved counterproductive: adding a second wave of fine-grained rules on a fresh 150-clip set gained only +0.9 overall while over-deleting content (−1.5) and adding 78 ms to TTFT; conversely, dropping the example and compressing the prompt from 1,262 to 436 tokens shaved only 13 ms (within noise) while dropping the score by **5.3 points**.

### Model Selection and the Reasoning Trade-off

Enabling reasoning boosts many complex tasks, but does it pay off for latency-sensitive, single-pass text editing? We served eight open models with SGLang on H200 GPUs and evaluated all 150 Qwen3-ASR final transcripts with reasoning off and at each model's lowest reasoning setting, alongside two cloud APIs (sent from an M4 over a 102 ms SSH tunnel, judged independently by Gemma-4-31B-IT, Claude Haiku 5.5, and DeepSeek V4.1 Flash, all within 1.6 points of one another):

| Configuration | M4 median total wait (ms) | Haiku | Gemma | DeepSeek |
|---|---:|---:|---:|---:|
| ASR only | 234 | 42.6 | 44.2 | 42.8 |
| Qwen3.6-35B-A3B | 512 | 74.8 | 75.1 | 74.7 |
| Qwen3.5-122B-A10B | 529 | 82.1 | 82.4 | 82.6 |
| Gemma 4 26B-A4B | 584 | 85.5 | 86.0 | 85.5 |
| GLM-5.3-Flash (effort low) | 634 | 84.1 | 85.1 | 84.6 |
| Qwen3.8-27B | 649 | 82.2 | 83.8 | 82.9 |
| **Gemma 4 31B (reasoning off)** | **677** | **89.8** | **89.7** | **89.1** |
| DeepSeek V4.1 Flash | 800 | 78.6 | 79.5 | 78.8 |
| Claude Haiku 5.5 API | 984 | 79.4 | 78.9 | 78.9 |
| Qwen3.8-27B (reasoning low) | 2,905 | 87.5 | 87.5 | 87.1 |
| DeepSeek V4.1 Flash (reasoning low) | 3,004 | 85.1 | 86.5 | 85.8 |
| Gemma 4 31B (reasoning) | 5,452 | 87.1 | 86.8 | 86.8 |
| Qwen3.5-122B-A10B (reasoning) | 11,475 | 81.8 | 81.9 | 81.8 |

*Wait includes both M4 recognition and revision. With reasoning on, Qwen3.5-122B-A10B exhausted its 16,384-token reasoning budget seven times without writing an answer; those replies were scored as empty text.*

<p align="center">
  <img src="images/voxt-revision-reasoning.svg" alt="Score and median wait for seven open models with reasoning off and on. Gemma 4 31B with reasoning off scores highest at 89.5 in 0.68 s; enabling reasoning adds 1.0 to 10.9 s across all models and none surpasses Gemma 4 31B with reasoning off." width="75%">
</p>

*Seven paired open models with reasoning off versus on (three-judge mean).*

Turning reasoning on raised scores by 4.2–8.2 points on four models, yet added 1.0–10.9 seconds to every model's wait—and none surpassed **Gemma 4 31B with reasoning off** (0.68 s, scoring 89.1–89.8 across judges). Enabling reasoning on Gemma 4 31B itself stretched latency to 5.45 s while lowering its mean score from 89.5 to 86.9. Faithful editing rewards disciplined single-pass instruction following; long reasoning chains tend to over-deliberate subtle edit boundaries while multiplying latency. Cloud APIs showed similar trade-offs: Claude Sonnet 5.5 beat Haiku 5.5 by only 1.1–2.4 points (within noise) at 670 ms extra wait, whereas Haiku 5.5 beat DeepSeek Flash API by 3.9 points with faster TTFT (496 vs. 774 ms). Rescoring our multi-turn and open-model evaluations with high-reasoning Claude Fable 5.2 shifted scores upward by 1–4 points overall while preserving every directional conclusion (Gemma 4 31B with reasoning off remained first at 90.7).

## End-to-End Evaluation: Voxt Against Existing Products

To capture network overhead, app-side editing logic, and OS text insertion together, we played the 150 held-out AASR-Bench utterances (83 Mandarin, 67 English) in real time through a virtual microphone into Voxt 2.1.4, VoiceInk (Whisper large-v3-turbo, tested alone and with local Qwen3-4B), and Wispr Flow installed on the same M5 Max, alongside Typeless replaying the same set. The receiving text editor timestamped every edit, measuring **insertion latency** from stop-key release to the final write. Voxt ran 8-bit Qwen3-ASR-1.7B with speculative decoding enabled, paired with local Ollama models, self-hosted SGLang models on H200s, and cloud APIs. Outputs were scored independently by Gemma-4-31B-IT, GPT-6.2 Astra, and Claude Fable 5.2, reporting the three-judge mean.

| Configuration | Median (s) | P95 (s) | Rubric | Chinese | English |
|---|---:|---:|---:|---:|---:|
| *Voxt, local* | | | | | |
| ASR only | **0.13** | **0.21** | 43.87 | 42.98 | 44.89 |
| + Qwen3-4B (Ollama) | 0.79 | 1.52 | 71.77 | 70.33 | 73.41 |
| *Voxt, self-hosted revision (SGLang)* | | | | | |
| GLM-5.3-Flash (4×H200, effort low) | 0.44 | 1.17 | 82.94 | 82.97 | 82.89 |
| Gemma 4 31B (2×H200, reasoning off) | 0.60 | 1.07 | **88.04** | 88.13 | 87.94 |
| *Voxt, API revision* | | | | | |
| DeepSeek V4.1 Flash (reasoning off) | 0.32 | 0.54 | 78.16 | 78.10 | 78.23 |
| Claude Haiku 5.5 | 0.77 | 1.44 | 79.13 | 80.61 | 77.43 |
| *Other products* | | | | | |
| VoiceInk + Qwen3-4B | 1.98 | 2.92 | 57.87 | 49.73 | 67.11 |
| Wispr Flow | 0.69 | 1.08 | 77.06 | 74.96 | 79.44 |
| Typeless | 2.36 | 5.15 | 86.32 | 84.18 | 88.76 |

*Representative configurations shown; all tested configurations (including Qwen3-30B-A3B, GPT-6.1 Sol, Claude Sonnet/Opus 5.5, and Kimi K3.1-Pro) appear in the frontier plot below.*

<p align="center">
  <img src="images/voxt-pareto.svg" alt="Rubric score against median insertion latency across all tested configurations. The Pareto frontier runs exclusively through Voxt: ASR only (0.13 s), DeepSeek V4.1 Flash (0.32 s), GLM-5.3-Flash (0.44 s), and Gemma 4 31B (88.04 in 0.60 s)." width="80%">
</p>

*Median insertion latency versus output quality: every point on the Pareto frontier is a Voxt configuration.*

Starting from ASR-only at 0.13 s and stepping up through DeepSeek V4.1 Flash (0.32 s / 78.16), GLM-5.3-Flash (0.44 s / 82.94), and Gemma 4 31B (0.60 s / 88.04), Voxt configurations form the complete Pareto frontier. Using the exact same local Qwen3-4B revision model, Voxt cuts insertion latency by more than half compared with VoiceInk while scoring 13.9 points higher. Against closed cloud products, Voxt achieves both lower latency and higher combined bilingual quality (Wispr Flow: 0.69 s / 77.06; Typeless: 2.36 s / 86.32).

## Where Voice Input Goes Next

Moving recognition and revision into speech time resolves post-stop wait, yet voice input is more than a faster replacement for typing—it is becoming the primary high-bandwidth interface for feeding continuous thought into digital workflows and AI agents. Three open directions remain.

**On-device concurrency for fully offline revision.** Today, speculative and multi-turn revision run only on remote models; when a user selects a local LLM, revision waits until recording stops so it does not contend with local ASR for the Mac's GPU and unified memory bandwidth. Achieving sub-second, fully offline revision requires interleaving or co-scheduling ASR and lightweight LLMs on the same chip during speech.

**Context awareness and voice command boundaries.** Revision currently sees only the transcript and a static dictionary, unaware of whether the cursor sits inside an IDE, a formal email, or a chat window. Coding benefits from aligning variable names and file paths with the active repository, email calls for tighter prose, and cross-piece self-corrections need bounded retroactive edits without jarring cursor jumps. Beyond text cleanup, speakers thinking aloud naturally interleave meta-commands—“delete that last sentence,” “make this a bullet list,” “send it to the team.” Hard-coding the system prompt to ignore instructions is an interim guardrail; a mature voice interface must ingest screen and application context without sacrificing privacy or TTFT, and reliably distinguish content to write from actions to execute.

**Cascade boundaries and native end-to-end models.** Pairing local ASR with a pluggable LLM offers the best open-source balance of quality, latency, and privacy today, but it carries inherent signal loss: ASR flattens stress, hesitation, and cadence into plain text, leaving the LLM to infer intent from words alone. Once on-device hardware can run native audio models that combine acoustic awareness with strong instruction following, the boundary between recognition and revision will dissolve. Even then, the physical timing constraint holds: any system that begins computing only after stop will scale with speech length, and finishing work while the user is still speaking remains the foundational principle for instant voice input.

## Appendix: Apple Silicon Hardware Notes and Reproduction

### Custom Metal and NAX Kernel Experiments on Apple Silicon

The merged native kernel stack ([#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190)) lowered M4 recognition wait from 915 ms to 770 ms via load-time FP16 audio encoding ([#4190](https://github.com/sgl-project/sglang-omni/pull/4190), halving 1.7B encoder time from 68.3 to 34.8 ms with 376/392 clips identical verbatim), MLX's fused `fast::rope`, SDPA, and shared RMSNorm ([#4187](https://github.com/sgl-project/sglang-omni/pull/4187)), queued decoding and load-time layer quantization ([#4188](https://github.com/sgl-project/sglang-omni/pull/4188), [#4189](https://github.com/sgl-project/sglang-omni/pull/4189)), and MLX patches reusing in-flight Metal buffers, extending SIMD GEMV to 6-bit weights, and caching completed 8-second windows across live refreshes ([#4181](https://github.com/sgl-project/sglang-omni/pull/4181), [#4182](https://github.com/sgl-project/sglang-omni/pull/4182)).

On an experimental branch, custom Metal and NAX kernels sped up inference across 392 CI clips plus 32 joined clips on an M5 Pro by 1.47× (0.6B) and 1.31× (1.7B) with NAX on, and 1.21× / 1.16× with NAX off. Three hardware findings stood out:

- **Bandwidth and dispatch ceilings in decode.** Inference faces three regimes: decode is memory-bound, prefill is compute-bound, and small models on large GPUs are dispatch-bound. For 6-bit 1.7B (1.40 GB weights per step), stock MLX QMV (quantized GEMV) already reached ~90% of the M4's 98.2 GB/s read bandwidth; custom aligned unpacking and K-splitting pushed reads to ~93 GB/s for a 4.1–5.5% decode gain. On the larger M5 Max GPU, 0.6B measured 1.076 ms/step versus a 0.612 ms bandwidth floor (57% efficiency); removing inter-dispatch barriers dropped it to 0.68 ms (90%), exposing ~0.43 ms across ~148 dependent dispatches (~3 µs each). Because Metal lacks an overlap-launch primitive like CUDA PDL, kernel fusion yielded the largest win: fusing q/k RMSNorm, RoPE, cache writes, and attention into one decode attention kernel accelerated M5 Pro decode by 18.6% on 0.6B (6.6% on 1.7B).
- **M5 NAX shifts encoder and prefill bottlenecks.** On macOS 26.2, M5's Neural Accelerator (NAX) speeds up matrix multiplications ~4× via Metal Performance Primitives TensorOps, turning convolutions into 59–66% of encoder time. A double-buffered implicit GEMM built on `matmul2d` (`conv_gelu_nax`, fusing bias and GELU) reached 88% of NAX peak and ran 3.9× faster than MLX's convolution, cutting encoder time from 21.3 / 23.6 ms to 12.8 / 15.2 ms (0.6B / 1.7B); a dedicated non-NAX single-channel kernel cut `conv1` on a 29 s clip from 2.23 ms to 0.63 ms. For prefill, porting upstream staged NAX tiles (`nax_qmm`, `nax_qmm_gated`) bypassed MLX's non-NAX split-K dispatch and cut M5 Pro prefill from 24.3 / 56.5 ms to 15.1 / 38.8 ms.
- **Template prefix guessing.** With automatic language detection, outputs nearly always open with `language <lang> <asr_text>`. Speculatively appending these two template tokens across prefill and the first forward step with greedy rollback collapses three opening steps into one, saving 34.1 ms (9.0%, ~2 decode steps) on 1.7B—matching the entire custom-kernel suite.

Once preview reuse and background decoding brought post-stop wait down to 226 ms, maintaining these hardware-specific Metal kernels was no longer worth the complexity, so they were kept off main.

### Revision Protocol and Prompt Cache Paging

Default revision requests pair the system prompt with the transcript wrapped in `<input>`/`</input>`, and Voxt extracts only the span between `<output>` and `</output>`. Sweeping 56 prompt lengths (981–2,845 tokens) on DeepSeek V4.1 Flash revealed page-aligned caching: a prompt of $p$ tokens caches $256\lfloor (p-128)/256 \rfloor$ tokens. Incremental speech updates shorter than 256 tokens fail to cross a page boundary, and even on a cache hit Voxt's typical ~1.1k-token chunks save only 0–12 ms (meaningful prefill savings reach ~730 ms only at 32k tokens, where decoding already takes tens of seconds).

### Code, Models, and PR Index

- **Voxt** is open-sourced under Apache 2.0 at [sglang-omni/Voxt](https://github.com/sgl-project/sglang-omni/tree/main/Voxt) (originating as VoxtMini with 931 GitHub stars before joining SGLang Omni at 2,007 stars; 5,464 installer and update downloads across 102 stable releases as of December 4, 2026).
- **Native ASR service:** [`sglang_omni_mlx/native`](https://github.com/sgl-project/sglang-omni/tree/main/sglang_omni_mlx/native); **DFlash draft models:** [Qwen3-ASR-1.7B](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-1.7B-dflash) and [Qwen3-ASR-0.6B](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-0.6B-dflash) (training covered in the [companion post](../speculative-decoding/spec-decode-speech.md)).

| PR | Change |
|---|---|
| [#2577](https://github.com/sgl-project/sglang-omni/pull/2577) | Move ASR inference into a standalone C++ service process |
| [#3285](https://github.com/sgl-project/sglang-omni/pull/3285) | DFlash speculative decoding for Qwen3-ASR on the native runtime |
| [#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190) | Native kernel stack: MLX buffer/6-bit QMV patches, refresh window reuse, fused ops, queued decode, load-time quantization, FP16 encoder |
| [#4589](https://github.com/sgl-project/sglang-omni/pull/4589) | Final pass reuses live-preview windows, KV cache, and candidate text; background dictionary prefill |
| [#4593](https://github.com/sgl-project/sglang-omni/pull/4593) | Re-align session windows via `final_start` after piece cuts and preserve dictionary KV |
| [#4747](https://github.com/sgl-project/sglang-omni/pull/4747), [#5072](https://github.com/sgl-project/sglang-omni/pull/5072) | Background decoding and candidate realignment; restart background decoding from piece cuts |
| [#4618](https://github.com/sgl-project/sglang-omni/pull/4618) | Speculative revision: generate at 0.5 s pauses, reuse, patch, or re-request at stop |
| [#4674](https://github.com/sgl-project/sglang-omni/pull/4674) | Targeted revision prompt rules for fillers, repetitions, self-corrections, and numbers |
| [#4950](https://github.com/sgl-project/sglang-omni/pull/4950) | Multi-turn incremental revision in one conversation starting at 45 s |

## Citation

If you use SGLang-Omni in your research, please cite our [technical overview](https://www.sglang.io/blog/spg-topology).

```bibtex
@misc{sglangomni2026,
  title        = {{SGLang Omni}: High-Performance Multi-Stage Pipeline Framework for Omni Models},
  author       = {{SGLang-Omni Team}},
  year         = {2026},
  month        = oct,
  howpublished = {\url{https://www.sglang.io/blog/spg-topology}},
  note         = {Code: \url{https://github.com/sgl-project/sglang-omni}}
}
```
