# Voxt：拓展语音听写的质量与延迟前沿

<!-- TODO: 替换为 Voxt 演示视频的 YouTube 链接与视频 ID -->
[![Voxt 演示视频](https://img.youtube.com/vi/ktJRE7AB2mU/hqdefault.jpg)](https://youtu.be/ktJRE7AB2mU)

随着大模型开始承接越来越复杂的任务，向机器交付完整 context 正在成为日常工作的新瓶颈。无论是给 coding agent 交代需求与约束、撰写 code review，还是记录临时成型的技术方案，我们都需要持续输出大段背景信息，远非过去输入几个关键词即可完成。开口说话每分钟可以顺畅输出两三百个字，思路也能连贯推进；但在键盘前，我们不得不先把想法整理成书面语再逐字录入，最日常的输入通道因此受限于手指的录入速度。

语音识别的准确率早已足够高，但日常写作中采用语音输入的用户依然不多。口语表达与书面文本存在天然差异：脱口而出的“把评审挪到周二，不对，周四”夹杂着停顿、语气词与中途改口，而最终需要发出的却只有“把评审挪到周四”。传统的语音输入工具只忠于音频原文，在 AASR-Bench 上，即便识别准确率很高的逐字稿也只能获得 40 到 47 分（满分 100），余下的整理工作全部留给用户手动编辑。如果语音输入法只能做到这一步，大多数用户很快就会重新回到键盘。

LLM 第一次让系统具备了将充满噪声的口语实时改写为书面终稿的能力，使语音有望成为带宽高于键盘的输入层。但如果将语音识别（ASR）与 LLM 润色串行排在停止录音之后，一个矛盾便随之出现：两个模型都必须等待用户按下停止键才开始处理整段输入，录音越长，识别耗时越久，LLM 重写全文的耗时也越久，等待时间随录音时长按 $O(T)$ 线性增长。语音本应最擅长表达长而复杂的思路，传统串行流水线却让更长的表达付出更长的等待，最终再次限制了语音输入的实用范围。

[Voxt](https://github.com/sgl-project/sglang-omni/tree/main/Voxt) 是一款基于 [SGLang Omni](https://github.com/sgl-project/sglang-omni) 的 macOS 开源 voice agent 应用，主要实现语音转录、任意语言翻译与语音改写三项核心功能。本文聚焦其中对实时交互要求最高的语音听写链路。在将端侧推理一路优化至 Apple Silicon 的硬件上限之后，我们验证了一个更根本的系统判断：**单纯压缩单次推理耗时无法消除线性等待；只有把说话过程转化为并行计算窗口，让识别与润色在停止录音之前就基本完成，停止后的等待才能降至与录音长度无关的 $O(1)$ 常数级。**

- **语音识别**：在 M4 上将停止后的等待中位数从 1,502 ms 降至 **226 ms**，录音每延长一秒仅增加 **2 ms**；连续口述 20 分钟，停止后也只需等待 **0.23 s**。
- **LLM 润色**：基于自部署的 DeepSeek V4.1 Flash，通过说话期间的投机生成与多轮增量润色，短听写中位等待从 688 ms 降至 **358 ms**，40 分钟长听写从 52.55 s 降至 **0.38 s**。
- **端到端表现**：在 M5 Max 上，Voxt 仅识别等待 **0.13 s**，搭配本地部署的 Qwen3-4B 在 **0.79 s** 内达到 71.77 分，接入 DeepSeek V4.1 Flash API 最快 **0.32 s** 达到 78.16 分，接入自部署的 Gemma 4 31B 在 **0.60 s** 内达到 **88.04 分**，构成了质量与延迟的完整 Pareto frontier。

## 问题边界：解耦流水线与线性等待

原生端到端音频语言模型虽然理论上可以直接从声波一步生成目标文本，同时利用重音、停顿与语调等声学线索，但在当前的笔记本电脑上，统一内存和有限的算力都难以承载一个同时具备强声学理解与精细文本编辑能力的大模型；如果将每一秒原始音频都上传云端，又无法满足音频数据留在本机的隐私要求。此外，端侧语音模型与通用 LLM 的演进节奏彼此独立，绑定在单一闭源系统中意味着用户既无法自主切换模型，也难以控制数据边界。

因此，Voxt 将听写拆分为**识别**与**润色**两个可独立替换的阶段。识别默认运行在 Mac 本机的 SGLang Omni 独立 C++ runtime 上（支持 Qwen3-ASR、MOSS-Transcribe-Diarize、Whisper 等十多种模型），也允许切换为 macOS 系统听写或远程服务；识别产出的转录稿随后通过统一接口（OpenAI 兼容接口或 Anthropic Messages API）交给用户选定的本地模型或云端 LLM 完成润色。用户既可以将两步全部留在本机实现完全离线，也可以在本地完成识别后仅向云端发送转录文本，使原始语音始终留在设备上。

<p align="center">
  <img src="images/voxt-overview-zh.svg" alt="Voxt 整体架构示意图：在任意 macOS 应用内通过快捷键触发实时语音流或搭配选中文本，由本地语音识别与可插拔 LLM 组成的解耦引擎在说话期间就开始计算，供转录、翻译与改写三种模式使用。" width="92%">
</p>

*Voxt 整体架构：端侧识别加可插拔 LLM，转录、翻译和改写三种模式共用；本文讲其中对延迟最敏感的转录链路。*

最初这套流水线完全串行：说话期间应用仅进行录音，停止后先对整段音频依次执行 encode、prefill 和 decode，再将整份转录稿交由 LLM 重写一遍。普通长度的听写在停止后往往需要等待两秒以上，长录音甚至会延长至数十秒。将识别与润色的主要计算前移至说话期间后，停止线右侧只剩结果核对与末尾极短一段音频的处理：

<p align="center">
  <img src="images/voxt-timeline-zh.svg" alt="时间线，三栏。改进前：说话时只录音，停止后先识别再润色，整段时间都在等待。改进后的短音频：说话时有实时预览，每次停顿都发出润色请求，早先的请求作废，最后一次在停止前发出并被采用，停止后只需核对。改进后的长音频：识别在说话期间分片段定稿，每个定稿的片段随即作为同一段对话的一轮送去润色（多轮润色），最后一段在停顿时提前发出（投机润色），停止后只需核对。后两栏的等待都很短。" width="90%">
</p>

*上栏为最初的串行流程，下两栏为现在的 Voxt（短音频与长音频）。识别和润色的大部分计算已经移到停止线之前。*

后文所有实验均以 AgenticASR 提出的 **AASR-Bench** 为 benchmark。该 benchmark 包含 917 条普通话和英文语音，每条附有目标文本及四维 rubric（内容保留、去除口语冗余 *filter*、数字标点格式、改写得当性），由 LLM judge 按百分制打分。正式评测采用 150 条留出测试集，长听写由同语种录音拼接而成并沿用原有 rubric。文中所有延迟均从按下停止键开始计时：端到端产品对比测至文本最后一次写入编辑器的**插入延迟**，识别实验测至交付最终稿的**最终转录等待**，润色回放测至收到最后一个润色 token 的**润色后文本等待**。由于同一输入重复润色存在随机波动，我们将低于约 3 分的差异视为测量噪声。

## 语音识别：从单步加速到计算复用

面对一条高延迟的端侧识别 pipeline，最直接的优化思路是加快模型推理本身。我们确实沿着这一路径推进至 Apple Silicon 的硬件上限，但随后引入的计算复用与后台 decode 才真正改变了延迟随长度线性增长的趋势。下表汇总了同一台 M4 上 8-bit Qwen3-ASR-1.7B 的累积收益，每一行均在上一行基础上叠加一项改动：

| Runtime（累积） | PR | 中位数 | P95 | 长录音（24 条，44–118 s） | 463 词典额外等待 |
|---|---|---:|---:|---:|---:|
| 普通 decode | [#4181](https://github.com/sgl-project/sglang-omni/pull/4181) 之前 | 1,502 | 3,377 | 2,757 | 2,333 |
| + speculative decoding（DFlash） | [#3285](https://github.com/sgl-project/sglang-omni/pull/3285) | 915 | 1,950 | 1,316 | 2,369 |
| + 原生 kernel 栈 | [#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190) | 770 | 1,457 | 949 | 2,313 |
| + 预览复用 | [#4589](https://github.com/sgl-project/sglang-omni/pull/4589) | 354 | 1,023 | 944 | 472 |
| + 分段复用 | [#4593](https://github.com/sgl-project/sglang-omni/pull/4593) | 341 | 913 | 623 | 165 |
| + 后台 decode 与重对齐 | [#4747](https://github.com/sgl-project/sglang-omni/pull/4747)、[#5072](https://github.com/sgl-project/sglang-omni/pull/5072) | **226** | **365** | **234** | **53** |
| 降幅 | | −85% | −89% | −92% | −98% |

*单位为毫秒。除单独标注的列外均来自 150 条测试语音；词典列在 20 条录音上测得，为加入 463 个合成词条后增加的平均等待；最后一行模拟开启润色（约 20 秒起分段定稿），不调用润色模型。*

<p align="center">
  <img src="images/voxt-runtime-length-zh.svg" alt="按录音长度分为 6 到 35 秒五个区间，从按下停止到最终转录稿的等待时间中位数。普通解码从 0.67 秒增长到 3.80 秒；加投机解码后从 0.42 增长到 1.75；加预览复用后从 0.24 增长到 1.12；加后台解码后保持在 0.22 到 0.25 秒之间。" width="72%">
</p>

*不同录音长度下的最终转录等待中位数：单步加速不断降低斜率，预览复用与后台 decode 则使曲线趋于水平。*

### 单步加速的边界

前三项改动集中在缩短单次完整识别的执行耗时。

首先是进程隔离与 runtime 重写。Voxt 1.x 采用 MLX Audio Swift 在应用主进程内运行推理，随后我们将推理逻辑剥离为独立的 C++ 服务（[#2577](https://github.com/sgl-project/sglang-omni/pull/2577)）。在 24 GB 内存的 M5 上运行 4-bit Qwen3-ASR-0.6B，短、中、长三组音频（2–78 s）的中位延迟分别下降 42%、43% 和 65%（长音频从 3,282 ms 降至 1,147 ms），吞吐从每秒处理 22.0 秒音频提升至 51.2 秒，峰值内存也从 4.24 GB 降至 2.32 GB，因为独立服务每次请求结束后会立即将空闲 MLX buffer 归还系统，应用闲置时也能直接停止该进程以回收全部内存。

其次是缓解 decode 阶段的内存带宽瓶颈。Qwen3-ASR 依次执行三个步骤：audio encoder 按 8 秒窗口处理 log-mel 特征，decoder 对全部 audio token 与 prompt 执行 prefill（每秒音频约 14 个 token），随后逐个 token 自回归 decode。Decode 每生成一个 token 都需要从内存中读取整套权重，6-bit 1.7B 模型每步读取约 1.40 GB，而 M4 读取带宽峰值约为 98.2 GB/s，仅读取一遍权重就至少耗时 14.3 ms。我们在 [#3285](https://github.com/sgl-project/sglang-omni/pull/3285) 中按 DFlash 实现了 speculative decoding（训练细节见[配套文章](../speculative-decoding/spec-decode-speech.md)）：由 1,600 小时中英日数据训练的轻量 draft model 读取识别模型的 hidden states，一次提出 7 个候选 token，识别模型将已验证的锚点与 7 个候选拼成 8-token block 做一次 forward 校验。校验 8 个 token 与生成 1 个 token 读取的权重总量相同，因此校验的耗时与生成相近，但每轮平均能确认 5.5 个 token。在 M5 上，8-bit 1.7B 的 decode 吞吐从 57 tok/s 提升至 189 tok/s（3.3×）；在 M4 上，150 条语音的中位等待从 1,502 ms 降至 915 ms。

紧接着我们合入了 FP16 audio encoder、MLX 融合算子与 queued decode 等原生栈优化（[#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190)，中位等待降至 770 ms），同时也在实验分支上针对 Apple Silicon 编写了自定义 Metal 与 NAX kernel，在 M5 Pro 上可将识别推理进一步提速 1.31×–1.47×（具体硬件瓶颈剖析见[附录](#附录apple-silicon-硬件瓶颈与复现索引)）。但随着单步计算逼近硬件上限，直接加速的局限变得十分清晰：1.7B 模型的 decode 已能占满约 90% 的带宽，换到参数更小的 0.6B 模型后，规模较大的 M5 Max 又受限于每步约 148 处 GPU dispatch 的串行依赖开销；与此同时，encode 与 prefill 本身已占据 392 条 CI 语料总耗时的近一半（115 / 250 s），在配置 463 个 ASR 词典词条时，带有词典的 prefill 会让每次听写额外增加约 2.3 s 等待，使 speculative decoding 的整体加速比从 1.76× 降至 1.27×。只要停止录音后必须从头处理整段音频，录音每延长一秒就会增加 44 ms 等待。正因如此，单步优化无法改变 $O(T)$ 的复杂度，这套与硬件强相关的自定义 Metal kernel 最终保留在实验分支，未合入主线。

### 说话期间的计算复用与后台 decode

要打破线性增长，必须复用说话期间已经完成的计算。用户说话时，界面约每秒刷新一次实时预览，识别模型实际上已经对大部分音频完成了 encode 与 decode。但早期的最终识别丢弃了这些中间结果，按下停止键后重新从头计算。我们分三步将说话期间的计算状态衔接进了最终识别：

<p align="center">
  <img src="images/voxt-reuse-zh.svg" alt="一条 30 秒录音在停止时的工作量。不复用时，最终识别对整段录音重新编码、预填充和解码。复用时，前三个完整的 8 秒窗口沿用实时预览已经算好的编码结果和 KV 缓存，预览的文字作为候选交给识别模型核对，只有最后不满一个窗口的音频需要从头处理。" width="85%">
</p>

*以 30 秒录音为例：停止后直接复用前三个完整 8 秒窗口的 encoder 输出与 KV cache，将实时预览作为候选文本批量校验，仅从头处理末尾不满 8 秒的尾段。*

1. **完整窗口、候选文本与词典 prefill 的复用（[#4589](https://github.com/sgl-project/sglang-omni/pull/4589)）。** Audio encoder 的 attention 局限在各自独立的 8 秒窗口内部，只要每次刷新时校验 log-mel 特征未发生变化，已完成窗口的 encoder 行与 KV cache 就可以直接沿用。同时，实时预览文本会作为 `guessed_text` 传入最终 prefill 做批量贪心校验，词典 prompt 也会在说话期间按每次 256 token 提前 prefill 进 KV cache。这一改动将中位等待从 770 ms 降至 354 ms，463 词典带来的额外等待从 2,313 ms 降至 472 ms。
2. **分段切点与 cache 起点的对齐（[#4593](https://github.com/sgl-project/sglang-omni/pull/4593)）。** 录音超过一定时长后，runtime 会利用 Silero 检测到的停顿分段定稿，停止后只需处理最后一个切点之后的尾段。但旧会话的 8 秒窗口从录音开头起算，与尾段起点错位，导致先前的窗口 cache 失效，带 463 词典的尾段因此需要等待 3.6 s。引入实时消息 `final_start {start_sample}` 后，每次切段都会保留词典 KV 并从新切点重新对齐 8 秒窗口，在 8 条 64–77 s 录音上将带词典尾段的等待从 3,618 ms 降至 879 ms（4.12×）。
3. **分歧后重对齐与后台 decode（[#4747](https://github.com/sgl-project/sglang-omni/pull/4747)、[#5072](https://github.com/sgl-project/sglang-omni/pull/5072)）。** 早先校验预览候选时，runtime 仅保留至第一个不匹配的 token——即便预览只在句中错了一个标点、后续几十个字与最终文本完全一致，后半段候选也会被整体丢弃。统计 917 条转录稿发现，仅保留一致前缀在长录音上只能覆盖 29% 的文本；改用最后两个已确认 token 在预览中向后搜索重新锚定后，所有时长组的覆盖率均回升至 96–97%。最后，后台 worker 每 8 秒复制已 prefill 的会话状态提前 decode 当前片段，停止后仅需去掉末尾 4 个尚未稳定的 token，校验最新预览并补齐最后数词。

我们在 12 条 5 到 20 分钟的中英文拼接录音上验证了长录音下的表现：

| 录音长度 | 普通 decode（ms） | WER / CER（%） | 加速版本（ms） | WER / CER（%） |
|---|---:|---:|---:|---:|
| 5 min | 1,382 | 6.31 / 4.83 | **202** | 5.80 / 4.49 |
| 10 min | 1,818 | 7.32 / 4.34 | **239** | 4.66 / 4.18 |
| 20 min | 2,212 | 6.42 / 4.18 | **227** | 4.69 / 4.06 |

*中位等待时间与错误率，加速版本对应上文累积表最后一行（模拟开启润色）。*

按总时长 $T$ 与停止时剩余未定稿音频时长 $r$（单位均为秒）对中位等待（单位毫秒）做线性拟合，结果如下：

$$
w_{\text{plain}} \approx \begin{cases} 37 + 104.9\,T & \text{未分段} \\ 258 + 97.3\,r & \text{分段后} \end{cases}
\qquad
w_{\text{fast}} \approx \begin{cases} 192 + 2.7\,T & \text{未分段} \\ 188 + 4.0\,r & \text{分段后} \end{cases}
$$

加速版本将普通 decode 每多一秒增加约 100 ms 的斜率降至每多一秒仅增 2.7 ms。无论连续口述一分钟还是二十分钟，识别停止后的等待都稳定在 0.2 秒左右，且准确率没有下降。

## LLM 润色：提前生成与质量权衡

语音识别的停止后等待降至 0.2 秒左右后，端到端延迟的主要耗时便转移到了 LLM 润色。与 ASR 将长音频压缩为短文本不同，LLM 润色近似一次等长重写，输入有多长，模型就要输出几乎等长的文本。围绕这一特点，我们依次处理了提前生成、长文切分、prompt 设计与模型选型四个核心问题。

### 为什么 Prefill Cache 解决不了长听写延迟

一次润色请求的总等待近似等于首 token 延迟（TTFT）与后续逐字 decode 耗时之和：

$$
t_{\text{total}} \approx t_{\text{TTFT}} + L \cdot t_{\text{dec}}
$$

短听写中 TTFT 确实占去一半以上时间（Claude Haiku 5.5 润色短听写，TTFT 中位数 548 ms，总耗时约 900 ms），但随着录音拉长，输出长度 $L$ 与录音时长成正比，自回归 decode 会迅速占据几乎全部时间。在自部署的 DeepSeek V4.1 Flash 上，5 分钟听写的 TTFT 仅需 0.13 s，随后的 6.73 s 全部消耗在生成 938 个输出 token 上；到 40 分钟时，总等待达到 52.55 s，而 TTFT 只占 0.38 s。

这解释了为什么在长文档问答或 RAG 场景中效果显著的 prompt cache 预热，在长听写润色中几乎无效：即便将 TTFT 压缩至零，5 分钟听写也只节省不到 2% 的时间，因为停止后要生成的 938 个输出 token 一个都没有减少。我们在 30 秒、5 分钟和 40 分钟三组各 30 条拼接听写上对比了说话期间反复 prefill（Prefill 0）与提前生成两类策略：

| 策略 | 停止后等待：30 s / 5 min / 40 min（s） | 评分：30 s / 5 min / 40 min | 5 min 停止后待写 token |
|---|---:|---:|---:|
| 未润色 | – | 43.8 / 44.7 / 45.2 | – |
| 朴素整段请求 | 0.92 / 6.86 / 52.55 | 76.7 / 66.7 / 70.1 | 938 |
| 说话期 Prefill 0（6 s） | 0.90 / 6.88 / 52.70 | 77.7 / 67.2 / 69.2 | 943 |
| 朴素分块（6 s） | 0.22 / 0.24 / 0.22 | 63.1 / 61.0 / 63.0 | 16 |
| 朴素分块（30 s） | 0.29 / 0.32 / 0.35 | 72.8 / 66.9 / 69.2 | – |
| **多轮润色（30 s）** | **0.30 / 0.34 / 0.38** | **75.5 / 70.5 / 71.7** | **30** |

*自部署 DeepSeek V4.1 Flash，计时不含识别与网络，按官方规则评分，每格 30 条听写。*

因此，我们按录音时长设计了两条说话期间提前生成的路径。针对短听写，远程模型启用**投机润色**（speculative revision，[#4618](https://github.com/sgl-project/sglang-omni/pull/4618)）：当 VAD（语音活动检测）检测到用户停顿满 0.5 秒时，Voxt 立即将截至此刻的转录稿发送给 LLM 并缓存结果。静音阈值的设定是在请求数与延迟收益之间权衡的结果——模拟测试表明，每次预览更新都发送请求可将等待降至 396 ms，但每条录音需发起 16.5 次请求；0.15 s 停顿需发起 3.3 次（490 ms）；因此我们选择 0.5 s，在请求开销与延迟缩减间取得平衡。停止录音后，应用将最终转录稿与当时发送的文本比对，按差异程度进入三条处理分支：

<p align="center">
  <img src="images/voxt-speculative-zh.svg" alt="投机润色的流程。说话停顿半秒时，Voxt 把截至当时的转录稿发给 LLM，回复先存起来。停止后，把最终转录稿和发出请求时的文本作比较：一致或只差标点、语气词、数字写法，就直接使用存下的回复；只有一两处短语不同，就在回复上原处修补；差别更大，就重新请求。" width="85%">
</p>

*投机润色：在 0.5 秒停顿处提前生成，停止后依据最终转录差异决定直接采用、客户端原处 patch 或重新请求。*

当最终转录稿与发送文本仅有一两处短语差异（每侧不超过 3 个词，位于 60 词窗口内）时，客户端直接用最终稿中对应的词原处 patch 缓存结果。在 71 对真实差异样本中，这一策略成功复用 58 对，其中 17 份 patch 结果有 11 份与重新发送请求逐词一致（同一新请求重复两次也只有 14 份逐词一致）。在 150 条真实录音回放上，开启投机润色将中位等待从 **688 ms 降至 358 ms**，评分变化小于测量噪声。

### 长文切分边界与照抄退化

录音超过一分钟后，单次整段请求即便借助投机润色提前发起，重写全文的耗时仍会将停止后的等待拉长至一两秒以上（44–118 s 录音中位数 1,015 ms，2.3–5 分钟达 2,121 ms）。要让长听写同样保持亚秒级响应，系统必须在说话期间逐段润色。

切分的主要风险是将一次改口分割在接缝两侧。假设用户口述“我们周二开会，不对，改到周三下午”，切点恰好落在“不对”之后，前一次请求只看见“我们周二开会，不对”，无法得知要改成的目标；后一次请求只看见孤立的“改到周三下午”，无从判断这是新安排还是对前文的更正。在 14 条专门构造的跨缝改口测试（每条抽样 3 次，含 15 次跨缝改口）中，并行独立拆分几乎全部失效（仅正确 0 至 1 次，而整段请求为 15/15），且这一现象在 Claude Haiku 5.5 与 Sonnet 5.5 上表现一致，属于切分本身的结构性缺陷；多轮对话配合回改指令 `<redo>` 可将跨缝改口正确数提升至 6/15。只要将前面各段的原文和润色结果保留在同一对话历史中（多轮润色），并将 30 秒块末尾未完的残句延续至下一块，模型即可将 30 秒和 5 分钟听写的得分提升至 78.7 和 73.8，高于朴素整段 2.0 和 7.1 分。

在 Voxt 的真实录音中，识别模型会在自然停顿处切出约 13 秒一段的片段。评测显示，对超过 44 秒的长录音，将每个识别片段作为同一对话的一轮比逐段独立润色高出 4.2 分；不过在 25 至 46 秒的较短听写上过早切换为多轮对话，分数反而会下降 3.6 分。因此，Voxt 从 **45 秒**起启用多轮润色（[#4950](https://github.com/sgl-project/sglang-omni/pull/4950)），在 36 条长录音上比逐段独立润色高出 2.9 分，中位等待保持在 0.47 s。

切分在长文本质量上还带来了额外收益：**单次请求的转录稿越长，LLM 越倾向于原样保留口语冗余，而非按规则清理。** 在 44–118 秒录音上，停止后发送单次整段请求比切分为 300 词以内的片段低 3.6 分；当转录稿超过 1,600 字符时，整段请求的输出中残留了 36% 的改口和语气词标记，比按识别片段逐段请求（23%）高出 13 个百分点。多轮分段润色在将 40 分钟等待从 52.55 s 降至 0.38 s 的同时，也显著抑制了长文本下的编辑退化。

<p align="center">
  <img src="images/voxt-revision-copying-zh.svg" alt="输出中残留的改口和语气词标记占比，按整段转录稿的长度分组。停止后发一次请求：200 字符以内残留 8%，200-400 字符为 17%，400-1,600 字符为 25%，超过 1,600 字符为 36%。每个已识别片段一次请求：分别残留 6%、13%、10% 和 23%。" width="66%">
</p>

*输出中残留的改口和语气词标记占比：转录稿越长，模型越容易原样复制，逐段处理能明显压低残留率。*

### Prompt 设计：规则与示范的边界

默认 system prompt 的核心约束十分明确：将输入视为待编辑文本，绝不回答或执行其中口述的问题，并尽量保留原有语种和用词。复盘错误案例后，我们归纳出四类高频问题——保留“我想想”“like”一类思考填充词、保留改口提示连同被撤回的前半句、将口语重复误判为强调、将口述的日期金额和时刻继续写成汉字或英文单词。我们在 prompt 中补齐了针对这四类问题的明确规则与汉字拆字处理（[#4674](https://github.com/sgl-project/sglang-omni/pull/4674)），并在末尾附上一条覆盖上述场景的示范样例：

```text
<input>
Um, can you send the, uh, the weekly report to Tom, sorry, I mean to Anna, before five? I need it before five, I really, I really need it before five.
</input>

<output>
Can you send the weekly report to Anna before 5? I really need it before 5.
</output>
```

这套修改在 150 条未见测试集上将 Claude Haiku 5.5 从 74.7 提升至 **80.6（+5.9 分，filter +14.8）**，将 DeepSeek Flash API 从 70.0 提升至 **79.2（+9.2 分）**，仅增加 247 个输入 token，延迟几乎没有变化。继续追加第二轮细粒度规则并无净收益：在新的 150 条测试集上，总分仅提高 0.9 分，过度删除导致 content 分下降 1.5 分，TTFT 也增加了 78 ms。删去示范样例并将 prompt 从 1,262 精简至 436 token 同样不可取，因为总等待仅缩短 13 ms（落在测量噪声内），总分却下降了 **5.3 分**。

### 模型选型与 reasoning 权衡

开启 reasoning 能够显著增强复杂推理任务的表现，但在听写润色这类延迟敏感、边界清晰的单遍编辑任务上，额外的思考开销是否带来净收益？我们在 H200 上使用 SGLang 自部署了八个开源模型，在 150 条相同的 Qwen3-ASR 最终稿上分别测试关闭 reasoning 与最低 reasoning 档，并加入两款云端 API 作为对照（请求从 M4 经 102 ms SSH 隧道发出，由 Gemma-4-31B-IT、Claude Haiku 5.5 与 DeepSeek V4.1 Flash 独立打分，三者分差均在 1.6 分以内）：

| 配置 | M4 总等待中位数（ms） | Haiku | Gemma | DeepSeek |
|---|---:|---:|---:|---:|
| 仅识别 | 234 | 42.6 | 44.2 | 42.8 |
| Qwen3.6-35B-A3B | 512 | 74.8 | 75.1 | 74.7 |
| Qwen3.5-122B-A10B | 529 | 82.1 | 82.4 | 82.6 |
| Gemma 4 26B-A4B | 584 | 85.5 | 86.0 | 85.5 |
| GLM-5.3-Flash（effort low） | 634 | 84.1 | 85.1 | 84.6 |
| Qwen3.8-27B | 649 | 82.2 | 83.8 | 82.9 |
| **Gemma 4 31B（关 reasoning）** | **677** | **89.8** | **89.7** | **89.1** |
| DeepSeek V4.1 Flash | 800 | 78.6 | 79.5 | 78.8 |
| Claude Haiku 5.5 API | 984 | 79.4 | 78.9 | 78.9 |
| Qwen3.8-27B（reasoning low） | 2,905 | 87.5 | 87.5 | 87.1 |
| DeepSeek V4.1 Flash（reasoning low） | 3,004 | 85.1 | 86.5 | 85.8 |
| Gemma 4 31B（reasoning） | 5,452 | 87.1 | 86.8 | 86.8 |
| Qwen3.5-122B-A10B（reasoning） | 11,475 | 81.8 | 81.9 | 81.8 |

*等待时间为 M4 上识别加润色的总耗时。Qwen3.5-122B-A10B 开启 reasoning 时有 7 次耗尽 16,384 token 的 reasoning budget 而未输出正文，按空文本计分。*

<p align="center">
  <img src="images/voxt-revision-reasoning-zh.svg" alt="七个开源模型关闭和开启思考时的分数与等待时间，每行一个模型。关闭思考的 Gemma 4 31B 得分最高，为 89.5 分，等待 0.68 秒；开启思考后，各模型的等待时间增加 1.0 到 10.9 秒，分数变化在 −2.6 到 +8.2 分之间，没有一个超过关闭思考的 Gemma 4 31B。" width="75%">
</p>

*七个可成对比较的开源模型在关闭与开启 reasoning 时的表现（三评审均值）。*

开启 reasoning 使四个模型的得分提高了 4.2 至 8.2 分，但全部七个模型的等待时间都增加了 1.0 至 10.9 秒，且无一超过**关闭 reasoning 的 Gemma 4 31B**（0.68 s，三评审 89.1–89.8 分）。Gemma 4 31B 自身开启 reasoning 后，等待增至 5.45 s，得分反而从 89.5 降至 86.9。忠实文本编辑需要克制而准确的指令遵循，过长的思维链容易在细微删改边界上过度发散，既显著拉高延迟又未必改善质量。云端 API 的评测指向同一结论：Claude Sonnet 5.5 仅比 Haiku 5.5 高 1.1 至 2.4 分（位于噪声范围内），等待却多出 670 ms；Haiku 5.5 相比 DeepSeek Flash API 高 3.9 分且 TTFT 更短（496 vs 774 ms）。我们使用高 reasoning 档的 Claude Fable 5.2 重评了多轮策略与开源模型结果，整体打分偏高 1 至 4 分，但各项对比的方向完全一致（Gemma 4 31B 关 reasoning 仍居首位，90.7 分）。

## 端到端评估：Voxt 与现有产品对比

为了将网络波动、应用侧编辑逻辑与系统写入开销纳入完整评测，我们将 150 条 AASR-Bench 留出语音（83 条普通话、67 条英文）通过虚拟麦克风实时播放给安装在同一台 M5 Max 上的 Voxt 2.1.4、VoiceInk（Whisper large-v3-turbo，测试仅识别和配本地 Qwen3-4B 润色）与 Wispr Flow，同时让 Typeless 回放同一批语音。接收文本的编辑器为每次写入打上时间戳，松开停止键至最后一次写入的耗时即为**插入延迟**。Voxt 侧固定使用 8-bit Qwen3-ASR-1.7B 开启 speculative decoding，搭配本地 Ollama、H200 上自部署的 SGLang 开源模型及多款商业 API，最终成稿由 Gemma-4-31B-IT、GPT-6.2 Astra 和 Claude Fable 5.2 独立打分取均值。

| 配置 | 中位数（s） | P95（s） | Rubric | 中文 | 英文 |
|---|---:|---:|---:|---:|---:|
| *Voxt，本地* | | | | | |
| 仅识别 | **0.13** | **0.21** | 43.87 | 42.98 | 44.89 |
| + Qwen3-4B（Ollama） | 0.79 | 1.52 | 71.77 | 70.33 | 73.41 |
| *Voxt，自部署润色模型（SGLang）* | | | | | |
| GLM-5.3-Flash（4×H200，effort low） | 0.44 | 1.17 | 82.94 | 82.97 | 82.89 |
| Gemma 4 31B（2×H200，关 reasoning） | 0.60 | 1.07 | **88.04** | 88.13 | 87.94 |
| *Voxt，API 润色模型* | | | | | |
| DeepSeek V4.1 Flash（关 reasoning） | 0.32 | 0.54 | 78.16 | 78.10 | 78.23 |
| Claude Haiku 5.5 | 0.77 | 1.44 | 79.13 | 80.61 | 77.43 |
| MiniMax M4（reasoning low） | 2.76 | 6.61 | 86.95 | 87.77 | 86.02 |
| *其他产品* | | | | | |
| VoiceInk + Qwen3-4B | 1.98 | 2.92 | 57.87 | 49.73 | 67.11 |
| Wispr Flow | 0.69 | 1.08 | 77.06 | 74.96 | 79.44 |
| Typeless | 2.36 | 5.15 | 86.32 | 84.18 | 88.76 |

*表中列出代表性配置，全部参测配置（含 Qwen3-30B-A3B、GPT-6.1 Sol、Claude Sonnet/Opus 5.5 和 Kimi K3.1-Pro 等）均绘制在下方前沿图中。*

<p align="center">
  <img src="images/voxt-pareto-zh.svg" alt="各配置的 rubric 分数与插入延迟中位数。前沿依次经过：仅识别的 Voxt（0.13 s）、Voxt 搭配 DeepSeek V4.1 Flash、Voxt 搭配 GLM-5.3-Flash，以及 Voxt 搭配 Gemma 4 31B（0.60 s 内 88.04 分）。Wispr Flow 位于前沿右下方，0.69 s 内 77.06 分；Typeless 在 2.36 s 时达到 86.32 分。" width="80%">
</p>

*插入延迟中位数与成稿质量：Pareto frontier 上的每一个点均来自 Voxt。*

从 0.13 s 的仅识别配置出发，依次接入 DeepSeek V4.1 Flash（0.32 s / 78.16 分）、GLM-5.3-Flash（0.44 s / 82.94 分）和 Gemma 4 31B（0.60 s / 88.04 分），Voxt 的配置完整构成了整张图的 Pareto frontier。同样搭配本地 Qwen3-4B 润色，Voxt 相比 VoiceInk 延迟降低超过一半，得分高出 13.9 分；相比闭源云端产品，Voxt 在更低延迟下取得了更高的中英文综合得分（Wispr Flow 为 0.69 s / 77.06 分，Typeless 为 2.36 s / 86.32 分）。

## 语音输入的后续演进方向

把识别与润色前移到说话期间，大幅缩短了停止后的等待，但这只是第一步。语音输入并不止步于更快的打字替代工具——它正在成为将连续思考无损接入数字工作流与 AI agent 的核心输入接口。沿着这一方向，还有三类问题有待解决。

**完全离线场景下的端侧并发调度。** 目前的投机润色与多轮增量润色均运行在远程模型上；当用户选择本地 LLM 润色时，模型必须等到录音停止后才能启动，以免在说话期间与本地 ASR 争抢同一块 Mac GPU 与统一内存带宽。要让完全离线方案同样在说话期间提前完成润色，就必须在端侧芯片上实现 ASR 与轻量 LLM 的错峰或并行调度。

**语境感知与语音操控边界。** 当前的润色阶段只接收转录文本与静态词典，无法感知光标所在的是 IDE、正式邮件还是即时通讯窗口。编写代码需要自动对齐当前仓库的函数名与路径，正式邮件需要更克制的书面表达，跨段回溯改口也需要局部修正已提交文本而不引发光标剧烈跳动。更进一步，边思考边口述时，说话人常会在正文中自然夹带元指令，例如“删除上一句”“整理为列表”或“发送给项目组”。依靠 system prompt 硬性禁止模型执行指令只是过渡方案；高带宽语音入口需要学会在守住隐私与 TTFT 预算的前提下吸纳屏幕及应用 context，并准确分辨文本内容与操作指令。

**级联边界与原生端到端模型。** 端侧 ASR 与可插拔 LLM 的解耦架构在当前开源生态下兼顾了质量、延迟与隐私，但它存在固有的信息损失：ASR 将重音、停顿与犹豫等声学线索全部压缩为纯文本，LLM 只能从字面推测说话人的真实语气。当未来的端侧硬件足以承载兼具声学理解与强指令遵循能力的原生音频模型时，识别与润色的边界终将消失。不过即便到了那一阶段，实时语音系统的基本物理约束依然成立：只要计算在停止键按下后才开始，等待就会随说话长度增长，利用说话时间提前完成计算始终是实现低延迟语音输入的根本原则。

## 附录：Apple Silicon 硬件瓶颈与复现索引

### Apple Silicon 上的 Metal/NAX Kernel 实验

合入主线的原生 kernel 栈改动（[#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190)）将 M4 识别等待从 915 ms 降至 770 ms，涵盖加载时 FP16 audio encoder（[#4190](https://github.com/sgl-project/sglang-omni/pull/4190)，1.7B encoder 耗时从 68.3 降至 34.8 ms，392 条音频中 376 条逐字一致）、MLX 内置 `fast::rope`/SDPA/共享 RMSNorm（[#4187](https://github.com/sgl-project/sglang-omni/pull/4187)）、queued decode 与加载时逐层量化（[#4188](https://github.com/sgl-project/sglang-omni/pull/4188)、[#4189](https://github.com/sgl-project/sglang-omni/pull/4189)），以及复用执行中 command buffer 持有的 Metal buffer、扩展 6-bit SIMD GEMV 与跨刷新窗口复用（[#4181](https://github.com/sgl-project/sglang-omni/pull/4181)、[#4182](https://github.com/sgl-project/sglang-omni/pull/4182)）。

实验分支上的自定义 Metal/NAX kernel 在 392 条 CI 与 32 条拼接音频上使 M5 Pro 在开启 NAX 时整体提速 1.47×（0.6B）/ 1.31×（1.7B），关闭 NAX 时提速 1.21× / 1.16×。这轮硬件剖析归纳出三条实测结论：

- **Decode 的带宽上限与 dispatch 下限。** 推理速度受三类瓶颈制约：decode 属于 memory-bound，prefill 属于 compute-bound，小模型在大 GPU 上主要受限于 GPU dispatch 的串行依赖开销。6-bit 1.7B 每步读取 1.40 GB 权重，原版 MLX 的 QMV（量化 GEMV）已利用 M4 实测带宽（98.2 GB/s）的约 90%，手写对齐解包与 K 维切分将其推至约 93 GB/s，decode 阶段仅提速 4.1–5.5%。在 GPU 规模更大的 M5 Max 上，0.6B 每步实测耗时 1.076 ms，仅达到带宽理论上限（0.612 ms）的 57%；移除调度 barrier 后回升至 0.68 ms（90%），差出的 0.43 ms 来自每步约 148 处串行依赖的 dispatch（每处约 3 µs）。由于 Metal 缺乏类似 CUDA PDL 的相邻算子重叠启动接口，通过算子融合直接削减 dispatch 次数收益最大——将 q/k RMSNorm、RoPE、cache 写入与 attention 融合为单个 decode attention kernel 后，M5 Pro 上 0.6B 的 decode 提速 18.6%（1.7B 为 6.6%）。
- **M5 NAX 重塑了 encoder 与 prefill 瓶颈。** macOS 26.2 上 M5 内置的 Neural Accelerator（NAX）经 TensorOps API 使矩阵乘法提速约四倍，卷积随之上升为 encoder 耗时的 59–66%。基于 `matmul2d` 的双缓冲 implicit GEMM（`conv_gelu_nax`，融合 bias 与 GELU）达到 NAX 峰值的 88%，较 MLX 原生卷积提速 3.9×，将 0.6B / 1.7B 的 encoder 耗时从 21.3 / 23.6 ms 降至 12.8 / 15.2 ms；单通道 conv1 的非 NAX 手写 kernel 将 29 s 音频从 2.23 ms 降至 0.63 ms。Prefill 阶段，移植上游 staged NAX tile（`nax_qmm` 与 `nax_qmm_gated`）绕开 MLX 误派非 NAX 路径的问题后，M5 Pro 的 prefill 耗时从 24.3 / 56.5 ms 降至 15.1 / 38.8 ms。
- **固定模板前缀猜测。** 自动语言检测的输出几乎总以 `language <语言名> <asr_text>` 开头。在 prefill 与首步 forward 中直接猜测这两个模板 token 并校验贪心一致（猜错即回退 cache），可将开头三步 decode 合并为一步，在 1.7B 上节省 34.1 ms（9.0%，约两步 decode），与整套手写算子的端到端收益相当。

随着计算复用与后台 decode 将停止后的等待降至 226 ms，维护这套与底层硬件高度耦合的自定义 Metal kernel 已无必要，因此未合入主线。

### 润色协议与 Prompt Cache 分页

Voxt 的默认润色请求由 system prompt 与 `<input>`/`</input>` 之间的转录稿构成，应用仅提取回复中 `<output>` 与 `</output>` 之间的正文。在 DeepSeek V4.1 Flash 上扫描 56 种 prompt 长度（981–2,845 token）后，我们测得含 $p$ 个 token 的请求实际缓存 $256\lfloor (p-128)/256 \rfloor$ 个：说话期间新增不足 256 个 token 时无法跨越 cache 页边界；即便命中，Voxt 发送的约 1.1k token 片段也仅节省 0–12 ms（直至 32k token 才节省约 730 ms，而此时 decode 本身早已耗时数十秒）。

### 代码、模型与 PR 索引

- **Voxt** 以 Apache 2.0 许可开源，源码与安装包位于 [sglang-omni/Voxt](https://github.com/sgl-project/sglang-omni/tree/main/Voxt)（早期作为 VoxtMini 发布获 931 stars，后并入 2,007 stars 的 SGLang Omni；截至 2026 年 12 月 4 日，102 个稳定版本累计下载 5,464 次）。
- **Native ASR 服务：** [`sglang_omni_mlx/native`](https://github.com/sgl-project/sglang-omni/tree/main/sglang_omni_mlx/native)；**DFlash draft model：** [Qwen3-ASR-1.7B](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-1.7B-dflash) 与 [Qwen3-ASR-0.6B](https://huggingface.co/wilsonzheng0327/Qwen3-ASR-0.6B-dflash)（训练方法见[配套文章](../speculative-decoding/spec-decode-speech.md)）。

| PR | 改动 |
|---|---|
| [#2577](https://github.com/sgl-project/sglang-omni/pull/2577) | 将 ASR 推理剥离为独立 C++ 服务进程 |
| [#3285](https://github.com/sgl-project/sglang-omni/pull/3285) | Native runtime 上 Qwen3-ASR 的 DFlash speculative decoding |
| [#4181](https://github.com/sgl-project/sglang-omni/pull/4181)–[#4190](https://github.com/sgl-project/sglang-omni/pull/4190) | 原生 kernel 栈：MLX 补丁、刷新窗口复用、融合算子、queued decode、加载时量化、FP16 encoder |
| [#4589](https://github.com/sgl-project/sglang-omni/pull/4589) | 最终识别复用实时预览的编码窗口、KV cache 与候选文本，后台 prefill 词典 |
| [#4593](https://github.com/sgl-project/sglang-omni/pull/4593) | 分段后通过 `final_start` 对齐会话窗口并复用词典 KV |
| [#4747](https://github.com/sgl-project/sglang-omni/pull/4747)、[#5072](https://github.com/sgl-project/sglang-omni/pull/5072) | 后台 decode 与候选重对齐，分段后从新切点重启后台 decode |
| [#4618](https://github.com/sgl-project/sglang-omni/pull/4618) | 投机润色：在 0.5 秒停顿处提前生成，停止时复用、patch 或重新请求 |
| [#4674](https://github.com/sgl-project/sglang-omni/pull/4674) | 润色 prompt 针对四类错例补全精准规则 |
| [#4950](https://github.com/sgl-project/sglang-omni/pull/4950) | 长听写从 45 秒起切换为单对话多轮增量润色 |

## 引用

如果你在研究中使用了 SGLang-Omni，请引用我们的[技术概述](https://www.sglang.io/blog/spg-topology)。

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
