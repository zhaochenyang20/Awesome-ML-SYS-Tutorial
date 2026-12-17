# ZONOS3-Small on SGLang-Omni: Voice cloning and transcription with one 61B model

*Zyphra & SGLang-Omni Team*

Suppose you've recorded a station announcement: “The last train leaves at six.” Then the schedule changes. ZONOS3-Small can transcribe the original announcement and use the same recording to read the correction in your voice: “The last train now leaves at seven.”

Together with Zyphra, we've added support for ZONOS3-Small to [SGLang-Omni](https://github.com/sgl-project/sglang-omni). Both requests run on the same checkpoint, through the same OpenAI-compatible server. The model fits on one H200 or two H100s in BF16. On the English SeedTTS voice cloning benchmark, our optimizations raised streaming throughput by **14.71% on one H200** and **13.62% on two H100s** with 16 requests in flight.

The same recording takes up four times as many positions in the prompt for voice cloning as it does for transcription. The two responses also stream differently. The server can forward text as the model writes it, but it needs codes from ten different steps to reconstruct the first audio frame.

## The ZONOS3-Small model

ZONOS3-Small is Zyphra's 61.4-billion-parameter mixture-of-experts (MoE) model for speech and text. Its chat format lets a user alternate between text and audio in a single turn. A transcription request can ask for speaker labels or pauses. A translation request specifies a target language. The same model can caption sounds, continue a recording or generate audio from a description.

For text to speech (TTS), you can describe a voice, supply a recording or assign a different reference to each speaker in a dialogue. If you have several clips of one speaker, give them the same speaker number. The server joins them into one reference, dropping the last frame of each clip except the final one. That frame includes padding that the model can interpret as the end of speech.

The model has 48 layers. In each group of four, three Gated DeltaNet (GDN) layers maintain a running summary of earlier positions. The fourth uses full attention to look up individual positions. The first layer has a dense feed-forward network. In each of the other 47 layers, a router picks 8 of 256 experts for each position.

## How one recording becomes two different prompts

SGLang-Omni runs ZONOS3-Small in three stages: `preprocessing`, `tts_engine` and `vocoder`. Say we have eight seconds of station audio. At 15 frames per second, that's 120 codec frames.

![Two paths for 120 audio frames. Preprocessing groups them into 15 rows for transcription or 60 for a voice reference. The shared engine generates text or audio codes. The vocoder stage forwards text or decodes complete frames.](images/zonos3-small-serving.svg)

For automatic speech recognition (ASR), the model's reference encoder groups eight frames into one input row, so the recording occupies 15 positions. For voice cloning, it groups only two frames per row. The recording now occupies 60 positions, followed by the new text to speak. These counts exclude instructions and control tokens.

There's an easy way to miss this difference when loading the checkpoint. `config.json` lists the general compression factor of eight. The TTS override, `refcomp_x_tts=2`, lives in the serving configuration. A loader that read only `config.json` would turn our 60-row voice reference into 15 rows.

### What the engine sends to the vocoder

The engine uses SGLang's `RadixLinearAttention` for the recurrent layers and `RadixAttention` for full attention. `OmniScheduler` batches requests and manages their state. The ZONOS3-Small runner decides what each request contributes to the next step.

On a text step, the model writes one token. For a streamed response, the vocoder stage forwards each new piece of text as soon as it forms complete characters. There's no audio to synthesize.

For speech, the codec needs ten codes per frame, each from a separate vocabulary of 4,096 entries called a codebook. The model can write ten codes in one step, but **the ten codes in a row belong to different frames**.

![Codebook 0 starts frame 0 on row 0. Codebook 9 finishes it on row 9, just as codebook 0 starts frame 9. The first two columns provide audio feedback for the next step.](images/zonos3-small-delayed-rows.svg)

*A new speech span with no audio prefix. Read across a row to see one model step. Follow the diagonal to see one frame of sound.*

Codebook 0 starts on row 0. Codebook 1 starts a step later and supplies its code for frame 0. By row 9 the runner has all ten codes for frame 0 and the first code for frame 9. From then on, each new row can complete another frame.

The vocoder converts complete frames to 44.1 kHz mono audio. For a long enough stream, the default first pass takes 16 frames and holds one back for the boundary with the next chunk. The listener gets about a second of audio. That's the playback duration of the chunk, not the wait for it to arrive.

### Where the work runs

The BF16 weights occupy about 123 GB. On two H100s the engine splits attention heads and expert matrices across both GPUs using tensor parallelism (TP). Preprocessing shares GPU 0 with one engine process, and the vocoder shares GPU 1 with the other.

| GPUs visible to the server | Preprocessing | Model engine | Vocoder |
|---|---|---|---|
| One H200 | GPU 0 | GPU 0, TP=1 | GPU 0 |
| Two H100s | GPU 0 | GPUs 0 and 1, TP=2 | GPU 1 |

One request can occupy more than one engine slot. For example, turn on reference guidance and the scheduler pairs the request with a copy of the prompt that omits the speaker recording. At each step the runner compares the two sets of scores, samples one row and feeds it to both copies. The extra copy costs a slot but never produces a second audio stream.

## Try it with your own recording

Follow the [SGLang-Omni installation guide](https://github.com/sgl-project/sglang-omni/blob/main/docs/get_started/installation.md) with a build that includes ZONOS3-Small. Start with the full Small checkpoint in `z3small/`, including its `serving/` directory. Small uses the audio codec from ZONOS3-Mini. The layout builder links the two downloads into a new directory without copying the model weights.

```bash
hf download Zyphra/ZONOS3-Mini --include "autoencoder/*" --local-dir z3mini
python z3small/serving/build_layout.py --hf z3small --codec z3mini --out z3small-serving
sgl-omni serve --model-path z3small-serving --port 8000
```

Save a short recording of yourself as `train.wav`. In a second terminal, ask the server to transcribe it:

```bash
curl -fsS http://localhost:8000/v1/audio/transcriptions \
  -F model=zonos3 -F file=@train.wav
```

Now use the same file as the voice reference. The client sends the audio inline, so the server doesn't need access to your filesystem.

```python
import base64
from pathlib import Path

import requests

clip = base64.b64encode(Path("train.wav").read_bytes()).decode("ascii")
response = requests.post(
    "http://localhost:8000/v1/audio/speech",
    json={
        "model": "zonos3",
        "input": "The last train now leaves at seven.",
        "ref_audio": "data:audio/wav;base64," + clip,
        "response_format": "wav",
    },
    timeout=120,
)
response.raise_for_status()
Path("correction.wav").write_bytes(response.content)
```

Play `correction.wav` alongside the original. To start playback before the full response arrives, use [streaming PCM](https://github.com/sgl-project/sglang-omni/blob/main/docs/basic_usage/tts.md) with `"stream": true` and `"response_format": "pcm"`.

## Five ways to speed up voice cloning

Every time the engine generates a row, it runs all 48 layers and samples ten audio codes. A few extra operations in one layer can add up over a sentence. We measured the effect of each change on complete voice cloning requests, including audio preprocessing and waveform synthesis.

| Part of the decode loop | What we changed |
|---|---|
| Row preparation and feedback | Copy complete rows in one pass and fuse three embedding lookups |
| Expert routing and execution | Rank experts one row at a time and tune matrix tiles for small batches |
| Block AttnRes | Reuse values across reductions and fold in the residual addition |
| Audio sampling | Check a shortlist of 256 codes before sorting it at full precision |
| CUDA Graph replay | Capture more batch sizes as requests finish |

### 1. Copying a complete row and preparing the next input

Look back at row 9 in the diagram. The ten codes belong to ten different frames, but the engine can store them together. Once all ten codebooks have passed the reference prefix, a row containing only ordinary audio codes needs just one list copy. At the start and end of a span, the runner still checks each column for padding, reference codes and end markers. When two requests share a sample for voice guidance, each keeps its own copy.

On one H200, this change took streaming throughput from 8.41 to 8.53 requests/s (+1.45%). On two H100s, the streaming difference fell within run-to-run variation and p99 completion time rose from 3.71 to 4.19 seconds in that comparison.

The vocoder eventually needs every audio code. The language model needs just three lookups for the next step, one for text and one each for codebooks 0 and 1. Even on a text step, the two audio padding IDs have learned embeddings.

One Triton kernel reads the text embedding, adds the two audio embeddings in order in FP32 and writes the BF16 result directly to the request's slot. The runner reuses row buffers and a vector of ones for advancing generation counters as the batch changes.

### 2. Choosing eight experts out of 256

Each of the 47 MoE layers makes this choice for every row. The original router assigned 16 rows to one Triton program, a unit of work on the GPU. With 14 rows ready, one program ranked all 14 sets of experts. We now launch 14 programs with two warps each.

The router uses two scores for each expert. It subtracts a balancing bias to decide who gets work, then uses the original score to decide how much each winner contributes. For finite adjusted scores, we encode the score and expert ID in a single sort key. If two scores tie, the smaller ID wins.

We can skip a normalization step. Dividing all 256 weights by their sum has no effect once we divide the eight selected weights by their own sum. The kernel reloads just the eight original scores for the selected experts. On two H100s, this change alone raised non-streaming throughput from 9.47 to 9.67 requests/s (+2.08%). A separate kernel normalizes the router input in a single read for small BF16 batches, accumulating in FP32.

Sixteen rows give us 128 expert assignments per layer. Even if every assignment goes to a different expert, half the experts sit idle. For 8 to 32 BF16 rows on one H200, we tuned `FusedMoE` to compute 64 output columns per tile with two pipeline stages. Streaming throughput rose 1.76% in the direct comparison. On two H100s the local matrices have a different shape. The same tile width improved non-streaming throughput by 1.10%, while streaming throughput stayed within run-to-run variation.

### 3. Reusing values in block AttnRes

ZONOS3-Small groups four layers into a block. Each sublayer learns how much to draw from completed blocks and from the running sum in the current block. This is block attention over residuals, or block AttnRes.

The completed blocks stay fixed while the current block runs. We compute their contributions for several sublayers together. The kernel reads each 2,560-element row in ten tiles of 256 values to calculate the weights, then uses those values again to form the weighted sum. For batches of 8 to 16 decode rows, it keeps the first five tiles in BF16 between passes. That saves half the second pass's tile loads. On two H100s, streaming throughput rose 1.17% in this comparison.

The running sum changes at every sublayer. For that part of the computation, we replaced five 512-element chunks with one 4,096-element reduction, masking off entries beyond 2,560. This took streaming throughput from 8.35 to 8.58 requests/s on two H100s. We also fused the residual addition into the mixing kernel, rounding the updated sum to BF16 before normalization.

### 4. Ranking audio codes with a checked shortlist

With 16 requests generating speech, a single step can produce 16 × 10 × 4,096 = **655,360 ordinary code scores**. The sampler needs to find the leading candidates in each codebook while preserving their exact order, including ties.

![For one codebook, shortlist 256 of 4,096 codes. If an omitted score beats the lowest retained score, repeat selection over all codes with full keys. Otherwise rerank the shortlist. Both paths feed the same sampler.](images/zonos3-small-audio-sampling.svg)

For BF16 audio logits with soft capping and a 256-candidate buffer, the kernel first packs a coarse score and the code ID into a short key. It then checks the boundary using the original scores. Could the best discarded code beat the weakest survivor? If so, the kernel repeats selection with full-width keys over all 4,096 codes. Equal scores favor the lower ID in both paths.

When the shortlist passes the check, the kernel measures the range of its encoded scores. If that range fits in 24 bits, the kernel sorts the 256 entries with 32-bit keys. The remaining eight bits preserve the order of ties. Wider differences trigger a full-width sort of the shortlist.

The sampler masks padding and only considers the end-of-audio code if it can enter the ranked set. It applies the request's top-k and top-p settings, then carries the winning code ID through the final reduction. For codebooks with a repetition penalty, one vector update removes the outgoing code and adds the incoming one. If the same code leaves and enters, its count stays unchanged.

These changes had smaller individual effects than the router work. In the H200 streaming tests, updating both ends of the repetition window together added 0.66%, while the shortlist alone changed throughput by −0.03%, within run-to-run variation.

### 5. Keeping CUDA Graphs close to the live batch size

A CUDA Graph records a sequence of GPU operations for a fixed batch size. Suppose the server has graphs for 12 and 16 rows. We start with 16 requests and one finishes after each step. With 15, then 14, then 13 requests left, the server still replays the 16-row graph. Across those three steps, the GPU processes six rows of padding.

![For 15, 14 and 13 live rows, replaying a size-16 graph adds one, two and three padding rows. Exact-size graphs run 42 rows instead of 48 over these three steps.](images/zonos3-small-graph-padding.svg)

*An example of three consecutive decode steps. The row counts illustrate padding, not a measured speedup.*

On one H200, adding sizes 14 and 15 reduced non-streaming p99 completion time from 4.71 to 3.81 seconds in that comparison. Adding sizes 9, 10, 11 and 13 later raised streaming throughput from 8.29 to 8.38 requests/s. The two-H100 launcher selects a common set of sizes for both ranks. Extra graph captures can increase startup time and memory use.

## Voice cloning performance

We tested English SeedTTS voice cloning at 16 concurrent requests. One H200 held the BF16 model. On two H100s, the GPUs split one model with tensor parallelism. Both configurations generated speech without speculative decoding.

![Throughput gains at concurrency 16. Two H100s gained 12.66% non-streaming and 13.62% streaming. One H200 gained 14.43% non-streaming and 14.71% streaming.](images/zonos3-small-throughput.svg)

The final benchmark summary reports the gains above for the optimized server. Each change in the preceding sections had its own comparison, so adding those percentages would give a misleading total.

We measured word error rate (WER) by transcribing the synthesized speech and comparing it with the requested text. The highest filtered WER in the final summary was **1.86% on two H100s** and **1.84% on one H200**. The filter excludes samples with WER above 50%. For context, in the separate run below, the highest unfiltered streaming WER on two H100s was 2.34%.

### Throughput and completion time

The last experiment measured the cost of allocating the counter increments on every step. We ran three passes of 1,088 requests per mode. The table shows the optimized server in that experiment. The percentage gains above come from the separate overall comparison.

| Hardware | Mode | Requests/s | p99 completion |
|---|---|---:|---:|
| 2 H100s | Non-streaming | 9.828 | 3.58 s |
| 2 H100s | Streaming | 8.963 | 3.61 s |
| 1 H200 | Non-streaming | 8.703 | 3.73 s |
| 1 H200 | Streaming | 8.517 | 3.96 s |

Streaming p99 measures how long it took to finish the response. A listener can start playback much earlier, when the first chunk arrives.

Streaming also makes the vocoder run more often on shorter pieces of audio. Capping each pass at 96 frames reduced peak memory by 724 MiB on one H200 in a separate test. Streaming throughput moved from 7.98 to 7.99 requests/s.

## Speculative decoding for text output

When the model transcribes “The last train leaves at six,” how many tokens can we get from a single pass? We trained a smaller model to guess up to seven tokens ahead. ZONOS3-Small checks the guesses in one pass, keeps the matching prefix and supplies one token of its own. If three guesses match before the first miss, the round advances four tokens.

We also tried drafting complete audio rows. In our pilot, every sampled column in a row had to pass verification. Across 14,649 starting positions, the estimated chance of accepting the first proposed audio row was just 0.03%. We concentrated the rest of the training on transcripts and chat answers.

### What the draft reads

We recorded ZONOS3-Small's own responses to LibriSpeech clips and UltraChat prompts, along with the internal vectors it used to generate them. With block AttnRes, the running sum inside one block leaves out information from the earlier blocks. We saved the mixed inputs to layers 3, 24 and 43 instead. Their scales differed by as much as 50x, so we normalized each vector separately.

On the same 15.5 million training positions, adding those three inputs to a one-layer draft that already saw the final hidden state raised the average number of tokens kept per round from 4.35 to 5.51 on transcription and from 2.59 to 3.48 on chat.

We expanded the training set to 67.8 million positions, including prompts. Our one-layer EAGLE-3-style draft predicts one token after another. DFlash proposes a block in parallel. DFlash2 adds a selector that considers the previous choice when picking from each position's 16 leading candidates. We used our own data collection and training loop with the `speculators` implementations of DFlash and DFlash2.

| Draft | Parameters | ASR tokens/round | Chat tokens/round |
|---|---:|---:|---:|
| EAGLE-3-style | 125M | 5.99 | 4.14 |
| DFlash | 531M | 5.45 | 4.08 |
| DFlash2 | 569M | 5.79 | 4.28 |

*Offline greedy decoding on 300 held-out clips and 300 held-out prompts. We counted the target's own token in each round. Only DFlash2 ran end to end.*

### Why chat gained more than transcription

We tested a greedy text-output prototype on two H200s. The baseline used the server's usual CUDA Graph for prefill, the pass that processes the prompt. When we captured the draft's input features inside that graph, chat answers broke down after a few tokens. We ran prefill eagerly for the prototype and switched GDN verification from Triton to FlashInfer. The ratios below compare the two server configurations.

| Task | Concurrent requests | Standard server, tokens/s | DFlash2 prototype, tokens/s | Ratio |
|---|---:|---:|---:|---:|
| Chat | 1 | 118.3 | 207.6 | 1.75x |
| Chat | 4 | 344.8 | 436.6 | 1.27x |
| ASR | 1 | 94.9 | 126.6 | 1.33x |
| ASR | 4 | 296.0 | 292.0 | 0.99x |

*One warm-up request and one timed pass per configuration on an earlier server build. Throughput counts output tokens over the full HTTP run, including one extra token per response.*

![At concurrency four, DFlash2 finished 100 chat prompts in 26.37 seconds versus 31.95 for the standard server. For 200 ASR clips it took 24.14 seconds versus 23.82. Both beat the corresponding no-draft eager runs.](images/zonos3-small-prefill.svg)

Chat answers averaged about 110 tokens and transcripts averaged 35. Chat had more opportunities to recover the cost of eager prefill. On the 200 clips at four requests at a time, the prototype saved 15.56 seconds against the eager baseline. Turning on the prefill graph without a draft saved 15.88 seconds.

The draft remains experimental. With eager prefill on both sides and one request at a time, 197 of 200 transcripts and 63 of 100 chat answers matched exactly. The baseline itself matched on only 68 of 100 chat answers when we changed concurrency from one to four. We still need to check the first differing tokens under matched kernels and measure task accuracy.

## Roadmap

For streaming speech, we want to measure how soon the listener hears the first chunk as more requests arrive. The delayed codebooks also suggest another experiment. On row 9, a wrong guess in codebook 9 changes frame 0 but has no effect on the input to the next step. Could we draft just the two feedback columns and let ZONOS3-Small sample the other eight during verification?

For text, the next step is to recover prefill graph replay while preserving the layer inputs the draft needs. The one-layer draft also merits a serving test: it kept the most tokens per round on transcription offline and has less than a quarter of DFlash2's parameters.

## Acknowledgments

We thank the Zyphra team for the model and the serving integration, and the SGLang-Omni contributors who worked on the runtime, benchmarks and draft models.

## Learn more

- [SGLang-Omni](https://github.com/sgl-project/sglang-omni)
- [Speech API and streaming examples](https://github.com/sgl-project/sglang-omni/blob/main/docs/basic_usage/tts.md)
- [Speculative decoding for speech and omni models](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315)
