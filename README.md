<p align="center">
  <img src="assets/teams.png" width="440" alt="Ant Group, Inclusion AI, LLaDA and Venus">
</p>

<h1 align="center">LLaDA3.0-Live<br>Listening, Speaking, and Delegating in Real-Time Full Duplex</h1>

<p align="center">
  <strong>AGI Research Center, Inclusion AI</strong> · <strong>AntAfu, Ant Group</strong> · <strong>Venus Team, Ant Group</strong>
</p>

<p align="center">
  <a href="#full-duplex-interaction">Full Duplex</a> ·
  <a href="#asynchronous-agent-delegation">Agent Delegation</a> ·
  <a href="#self-speculative-decoding">Self-Speculative Decoding</a> ·
  <a href="#conversational-dynamics">Benchmarks</a> ·
  <a href="#citation">BibTeX</a>
</p>

<!-- Project links from the technical report. Enable each link when it is public.
<p align="center">
  <a href="https://github.com/inclusionAI/LLaDA3.0-Live">GitHub</a> ·
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live">Hugging Face</a>
</p>
-->

**LLaDA3.0-Live** is a real-time speech-to-speech model that can listen, speak, and delegate tasks to agents at the same time.

## ✨ Highlights

- 🎙️ **Native Full-Duplex Interaction.** LLaDA3.0-Live keeps listening while it speaks, so it can handle pauses, distinguish brief acknowledgments from interruptions, and adapt its reply mid-sentence. It scores **96/100** on the Artificial Analysis Conversational Dynamics benchmark with a reported response latency of **500 ms**.

- 🤖 **Asynchronous Agent Delegation and Collaboration.** LLaDA3.0-Live keeps the conversation going while background agents work and brings their results into the dialogue as they arrive. Paired with a general-purpose computer use agent (CUA) such as [**Agent-Venus**](https://github.com/inclusionAI/Agent-Venus), it enables fine-grained control across apps, similar to Skydive. Users can correct an action or change the goal by voice while a task is in progress.

- ⚡ **Diffusion-Powered Self-Speculative Decoding.** LLaDA3.0-Live uses block diffusion to draft multiple tokens in parallel and autoregressive decoding to verify them in a single pass. Jointly training both paths on a shared backbone reduces sequential decoding steps and **speeds up inference** without a separate draft model.

- 🔊 **Expressive Streaming Speech Synthesis.** The Talker synthesizes the first audio frame in approximately **10 ms** and streams speech at **24 kHz**. Users can fine-tune prosody, emotion, dialect, and nonverbal cues such as laughter and sighs.

## Run LLaDA3.0-Live

Choose one implementation and follow its cookbook in a dedicated Python environment. Both default to AR greedy decoding and support SelfSpec greedy verification and rejection sampling.

| Implementation | Start here | Default setup |
| --- | --- | --- |
| [Transformers + PyTorch](hf/README.md) | [Start the Web demo or replay a recording](hf/docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu) | One GPU for the Thinker and Talker |
| [SGLang + SGLang-Omni](sglang/README.md) | [Serve the Web demo and test eight simultaneous calls](sglang/docs/cookbook/llada_live.md) | One GPU for the Thinker and one for the streaming Talker |

The [Thinker](hf/llada_live_thinker/modeling_llada_live.py) and [Talker](hf/llada_live_tts/modeling_talker.py) implementations are included here. Both runtimes [load one pinned Hugging Face snapshot](docs/cookbook/README.md#use-one-checkpoint). Each can also be [exported independently](docs/cookbook/README.md#export-one-implementation). See [Contributing](CONTRIBUTING.md).

The serving runtime builds on [SGLang](https://github.com/sgl-project/sglang) and [SGLang-Omni](https://github.com/sgl-project/sglang-omni).

## 📚 Model Introduction

LLaDA3.0-Live uses a **Thinker–Talker** architecture. The Thinker decides when to speak, what to say, and when to call an agent. The Talker starts synthesizing speech as soon as it receives the first text tokens. Both run while new audio comes in.

![The streaming audio encoder feeds the Thinker, which routes spoken text to the Talker and exchanges requests and results with a background agent.](assets/architecture.png)

| Component | How it works |
| --- | --- |
| Streaming audio encoder | Converts each **400 ms** chunk of user speech into five audio embeddings, using up to eight preceding chunks for context. |
| Thinker | The LLaDA3.0-Live Thinker uses a mixture-of-experts backbone with **7.9B total parameters** and **1.3B active per token**. It predicts an interaction state and up to five content tokens per chunk. |
| Talker | Streams **24 kHz** speech with control over intonation, speaking rate, loudness, emotion, and dialect. |

### Full-Duplex Interaction

The Thinker chooses among `listen`, `silence`, `response`, and `backchannel` every 400 ms, even during playback. If you say “right” as it explains something, it can keep going. If you say “wait, I meant tomorrow,” it can revise the rest of the answer.

### Asynchronous Agent Delegation

When a request needs an external tool, the Thinker can acknowledge it aloud and send a separate request to a background agent. Our extended SGLang-Omni runtime routes text inside `<delegation>…</delegation>` to the agent and keeps it out of the audio stream. When the result arrives, the Thinker uses the latest conversation history to decide when and how to share it.

> **User** — What’s the weather in Hangzhou?<br>
> **LLaDA3.0-Live** — Let me check that.<br>
> *In the background, the weather service returns 18 °C. The model keeps listening throughout the lookup.*<br>
> **LLaDA3.0-Live** — It’s 18 degrees in Hangzhou.

![Timeline of the Hangzhou weather example. The spoken acknowledgment overlaps with the delegation request, and the returned temperature informs the follow-up.](assets/weather.png)

#### Voice-guided desktop tasks with Agent-Venus

[**Run the voice-controlled Mac demo**](examples/agent_venus/README.md) with LLaDA3.0-Live and [Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B). With both services ready, double-click `examples/agent_venus/run.command`, confirm the endpoints and speak your own task. Change the goal while the agent is working. Run `./run.command --smoke` from the demo folder to check both services with an isolated button.

### Self-Speculative Decoding

The Thinker learns **block diffusion (BD)** and **autoregressive (AR)** prediction together. The BD path drafts several tokens in parallel. The AR path verifies the block in one pass and accepts the longest prefix that matches its greedy predictions.

![The draft reads “Let me check this.” The verifier predicts “that” instead of “this,” so it accepts “me check” and discards the rest of the draft.](assets/decoding.png)

Both paths share the same backbone, output head, and audio features. Each audio chunk is encoded once, and the Thinker serves as its own draft model.

## 📊 Evaluation Results

### Conversational Dynamics

Artificial Analysis evaluates how voice models handle pauses, turn-taking, interruptions, and backchannels. LLaDA3.0-Live has the highest average among the open-source models in the technical report’s comparison.

| Model | Access | Average ↑ |
| --- | --- | ---: |
| GPT-Live | Closed | 0.973 |
| Gemini 3.8 Live | Closed | 0.961 |
| **LLaDA3.0-Live** | **Open** | **0.960** |
| GPT-Realtime | Closed | 0.939 |
| GPT-Realtime-2.1-mini | Closed | 0.917 |
| PersonaPlex | Open | 0.910 |
| GPT-4o-Realtime | Closed | 0.898 |
| Gemini 3.1 Flash Live Preview | Closed | 0.743 |
| FLM-Audio | Open | 0.620 |
| Moshi | Open | 0.610 |
| Freeze-Omni | Open | 0.587 |
| NemotronLabs-VoiceChat | Open | 0.529 |

*Table 8 of the technical report gives averages on a 0–1 scale, where 0.960 corresponds to 96/100.*

### Streaming Speech Synthesis

The Talker generates its first audio frame in approximately **10 ms**. This measures speech synthesis alone. The **500 ms** figure above measures response latency for the full system.

| Model | Seed-TTS-Eval CER ↓ | Seed-TTS-Eval WER ↓ | Robustness CER ↓ | UTMOSv2 ↑ |
| --- | ---: | ---: | ---: | ---: |
| GPT-Realtime-2 | 2.80% | 1.93% | 5.31% | 3.32 |
| Qwen3.5-Omni-plus | 1.03% | 1.31% | 3.62% | 3.29 |
| MiniCPM-o 4.5 | 1.25% | 1.37% | 3.87% | 3.02 |
| Qwen3-Omni | 1.40% | 1.93% | 3.52% | 3.34 |
| NemotronLabs-VoiceChat | — | 1.68% | — | 3.73 |
| **LLaDA3.0-Live** | **1.20%** | **1.61%** | **1.69%** | **3.45** |

*Results follow Table 6 of the technical report. CER and WER measure character and word error rates. The internal robustness set contains 400 cases, including proper names, numbers, and Chinese–English code-switching. UTMOSv2 estimates speech naturalness.*

<details>
<summary><strong>Speech control by instruction</strong> · Success rates from Table 7</summary>

| Attribute | LLaDA3.0-Live | GPT-Realtime-2 | Qwen3.5-Omni-plus | MiniCPM-o 4.5 | Qwen3-Omni |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intonation | **100.00%** | 98.00% | 100.00% | 98.67% | 80.00% |
| Speaking rate | **100.00%** | 97.33% | 93.33% | 96.67% | 58.67% |
| Loudness | **99.33%** | 99.33% | 98.00% | 96.67% | 67.33% |
| Emotion | **99.14%** | 99.71% | 98.00% | 95.71% | 89.14% |
| Paralinguistic features | **81.27%** | 77.64% | 56.00% | 33.82% | 28.18% |
| Dialect | **57.40%** | 28.20% | 18.42% | 27.70% | 19.60% |

</details>

## Citation

If you use LLaDA3.0-Live in your research, please cite the technical report.

```bibtex
@techreport{chen2026llada3live,
  title       = {{LLaDA3.0-Live}: Listening, Speaking, and Delegating in Real-Time Full Duplex},
  author      = {Chen, Haoxing and Chen, Xueyi and Cui, Zhiyu and Gu, Jinjie and
                 Huang, Yuge and Jiang, Yilei and Li, Hao and Li, Jianguo and
                 Li, Yuke and Lan, Zhenzhong and Liu, Huabin and Liu, Kaiyang and
                 Liu, Haoxuan and Liu, Jian and Liu, Lin and Liu, Zihang and
                 Lou, Yuxuan and Ma, Yuxin and Ma, Guobin and Sun, Xiusong and
                 Sun, Renhe and Tao, Ye and Wang, Huanyu and Wei, Lingxiao and
                 Wu, Jincenzi and Wu, Rumeng and Xing, Yipeng and Yan, Chenyi and
                 Yang, Kai and Zhang, Yingtao and Zhang, Zhihui and Zhou, Yuan and
                 Zhu, Liwang and Zhu, Pengcheng},
  institution = {Inclusion AI and Ant Group},
  year        = {2026}
}
```
