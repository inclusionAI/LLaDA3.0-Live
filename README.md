<p align="center">
  <img src="assets/teams.png" width="440" alt="Ant Group, Inclusion AI, LLaDA and Venus">
</p>

<h1 align="center">LLaDA3.0-Live<br>Listening, Speaking, and Delegating in Real-Time Full Duplex</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44721"><img src="https://img.shields.io/badge/Technical%20Report-2612.44721-b5212f.svg?logo=arxiv&amp;logoColor=white" alt="Technical Report on arXiv (2612.44721)"></a>
  <a href="https://www.inclusion-ai.org/LLaDA-Research/blog/llada3-live/"><img src="https://img.shields.io/badge/Blog-00857C.svg?logo=readme&amp;logoColor=white" alt="Blog"></a>
  <br>
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live" title="Hugging Face weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-LLaDA3.0--Live-yellow" alt="Hugging Face weights"></a>
  <a href="https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live" title="ModelScope weights"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Checkpoint-LLaDA3.0--Live-624aff" alt="ModelScope weights"></a>
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF" title="Hugging Face GGUF weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-GGUF-yellow" alt="Hugging Face GGUF weights"></a>
  <a href="https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live-GUFF" title="ModelScope GGUF weights"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Checkpoint-GGUF-624aff" alt="ModelScope GGUF weights"></a>
  <br>
  <a href="#web-demo-on-one-gpu"><img src="https://img.shields.io/badge/Quick%20Start-Web%20Demo-1677ff" alt="Quick start with the web demo"></a>
  <a href="sglang/docs/cookbook/llada_live.md"><img src="https://img.shields.io/badge/SGLang-Serving-7254d8" alt="SGLang serving guide"></a>
  <a href="#bibtex"><img src="https://img.shields.io/badge/Cite-BibTeX-b5212f" alt="BibTeX"></a>
</p>

<p align="center">
  <strong>Inclusion AI</strong> &nbsp;·&nbsp; <strong>AntAfu</strong> &nbsp;·&nbsp; <strong>Venus Team</strong><br>
  Ant Group
</p>

**LLaDA3.0-Live** is an open-source, full-duplex speech-to-speech model for Chinese and English. It listens while it speaks, so it can keep talking through a brief “mm-hmm” or pause when you interrupt. If an agent is searching in the background, you can say “Actually, check Friday instead” to update the request by voice.

## ✨ Highlights

- 🎙️ **Full-duplex conversation.** LLaDA3.0-Live scored **94.3/100** on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark. On Full-Duplex-Bench v1.5, it stopped speaking **600 ms** after an interruption began and replied **990 ms** after it ended, on average.
- 🤖 **Asynchronous delegation.** You can give [Agent-Venus](https://github.com/inclusionAI/Agent-Venus) new instructions by voice while it works on your desktop. LLaDA3.0-Live achieved up to **53.0% Pass@1** on [Full-Duplex-Bench v3](assets/duplex-benchmarks.png), the highest score among the open-source systems evaluated.
- ⚡ **Self-speculative decoding.** The Thinker drafts tokens with block diffusion and verifies them autoregressively on the same backbone. The self-speculative variant averaged **2.63 tokens per forward pass**.
- 🔊 **Expressive speech.** The Talker streams **24 kHz** audio with control over pitch, speaking rate, loudness, emotion, dialect, and nonverbal sounds. It produced its first frame about **10 ms** after synthesis began.

![LLaDA3.0-Live and seven baselines on audio, reasoning, recognition, conversation, delegation, and synthesis benchmarks.](assets/figure-1-benchmarks.png)

*Figure 1. General capabilities (left) and full-duplex interaction (right). Dark blue bars show LLaDA3.0-Live. Longer bars indicate better performance.*

## 📚 Model Architecture

The encoder converts each 400 ms chunk of 16 kHz mono audio into five embeddings. The **Thinker** processes them with a **7.9B** mixture-of-experts backbone that activates **1.3B parameters per token**. The **Talker** converts reply text into 80 ms audio frames, while the runtime routes validated task requests to an external agent.

![Thinker routes speech text to Talker and requests to a backend. The next panels show draft verification and a weather lookup during a conversation.](assets/figure-2-architecture.png)

*Figure 2. [Thinker–Talker architecture (a)](assets/architecture.png), [self-speculative decoding (b)](assets/decoding.png), and [a weather lookup during a live conversation (c)](assets/weather.png).*

## 📊 Evaluation Results

![LLaDA3.0-Live scores 94.3 out of 100 on conversational dynamics and up to 53.0% Pass@1 on task delegation. Mean turn-taking, stop, and post-interruption reply times are 0.73, 0.60, and 0.99 seconds.](assets/duplex-benchmarks.png)

*The upper panels show the top nine results per benchmark. The Full-Duplex-Bench v3 chart shows the best result for LLaDA3.0-Live. Pass@1 was 53.0% with DeepSeek4.1-Flash or Ling3.3-Flash and 49.0% with Qwen3.5-9B. Hosted API latencies exclude measured network round-trip time.*

### Decoding Efficiency

The self-speculative variant averaged **2.63 tokens per forward pass** compared with **1.00** for the autoregressive baseline. The variants differed in both pre-training and decoding. The time per pass can vary, so the ratio alone cannot predict end-to-end speedup.

In a separate spoken question answering test, enabling CUDA Graph increased throughput from **129.34 to 426.33 text tokens/s**. The 95th-percentile time to the first text token rose from 54.97 to 57.52 ms. Each configuration ran 360 requests without SGLang.

## 📌 Quick Start

Use [Transformers and PyTorch](hf/README.md) for a single conversation on one GPU. For concurrent calls, see the [SGLang deployment guide](sglang/docs/cookbook/llada_live.md). Both runtimes use the [same checkpoint](docs/cookbook/README.md#use-one-checkpoint) and [browser client](web/).

### Local inference with GGUF

- **[llama.cpp + GGML](docs/cookbook/llada_live_gguf.md)** — Start a single-user voice call in your browser or replay a WAV file on CPU, CUDA, Metal, or Vulkan. The native runtime runs without PyTorch.
- **[MLX on Apple silicon](docs/cookbook/llada_live_mlx.md)** (experimental) — Replay a WAV file and synthesize a spoken reply offline. Prepare the Thinker cache from GGUF before the first run.

Download GGUF weights from [Hugging Face](https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF) or [ModelScope](https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live-GUFF). Follow the [weight selection guide](docs/cookbook/llada_live_gguf.md#get-the-weights) and keep the files separate from the original checkpoint. Both paths use greedy autoregressive decoding. For self-speculative decoding, use Transformers or SGLang with the original checkpoint.

### Web demo on one GPU

Start at the repository root on Linux with Python 3.12 and a BF16-capable NVIDIA GPU. Replace `YOUR_REVIEWED_COMMIT_HASH` with a reviewed [checkpoint revision](https://huggingface.co/inclusionAI/LLaDA3.0-Live/commits/main). Keep each revision in its own directory outside the source tree.

```bash
cd hf
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hf.txt -r requirements-tts.txt
export CUDA_VISIBLE_DEVICES=0
REVISION="YOUR_REVIEWED_COMMIT_HASH"
export MODEL_ROOT="$HOME/models/LLaDA3.0-Live-$REVISION"
hf download inclusionAI/LLaDA3.0-Live --revision "$REVISION" --local-dir "$MODEL_ROOT" &&
  python serve_web.py --model-root "$MODEL_ROOT"
```

Open [the call page](http://127.0.0.1:18884/) on the GPU host. Select **Microphone**, start a call, and ask for a story. Interrupt with “Make it shorter” while the assistant is speaking. You can also select **Audio file** to try a recording. The demo previews delegation requests locally. It does not execute them.

Transformers and SGLang default to greedy autoregressive decoding. To try self-speculative decoding in the [Transformers web demo](hf/docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu), append `--mode self_spec` to the launch command. Add `--sampling rejection` for rejection sampling on speech tokens.

### Replay a recording

Stop the web demo with Ctrl+C to free the GPU. In the same shell, replace `question.wav` with a 16 kHz mono recording and choose an unused output path.

```bash
python run_duplex.py --model-root "$MODEL_ROOT" --audio question.wav --output reply.wav
```

The script saves the first spoken reply as a 24 kHz WAV file. For English output, append `--language english`.

### Synthesize speech from text

To try the Talker on its own, run this command in the same environment. It writes 24 kHz mono audio to `hello.wav`.

```bash
python -m llada_live_tts --model "$MODEL_ROOT/talker" --language English \
  --text "It's eighteen degrees in Hangzhou." --out hello.wav
```

## 🚀 SGLang Support

The [SGLang and SGLang-Omni runtime](sglang/README.md) runs the Thinker on one GPU and the Talker on a second GPU with eight synthesis slots. Use a separate Python environment for this runtime.

1. [Install the serving stack](sglang/docs/cookbook/llada_live.md#install-the-serving-stack) and [set `DUPLEX_MODEL_ROOT`](sglang/docs/cookbook/llada_live.md#configure-the-service) to the same snapshot you downloaded above.
2. [Start a call](sglang/docs/cookbook/llada_live.md#start-a-call) and check the service status.
3. [Test eight concurrent calls](sglang/docs/cookbook/llada_live.md#verify-eight-calls) or [connect a background agent](sglang/docs/cookbook/llada_live.md#background-tasks).

### Skydive-like PoC

The [macOS demo](examples/agent_venus/README.md) pairs LLaDA3.0-Live with [Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B). You can change a task by voice while the agent is working. With both services ready, run `./run.command --smoke` from `examples/agent_venus/` to check them with an isolated button. Before starting a desktop session, review [what the client shares](examples/agent_venus/README.md#start-on-macos) with each endpoint.

## 🛠️ Development

- Explore the [Thinker](hf/llada_live_thinker/modeling_llada_live.py), [Talker](hf/llada_live_tts/modeling_talker.py), and [streaming Python API](hf/docs/cookbook/llada_live_hf.md#python-api).
- [Export a single runtime](docs/cookbook/README.md#export-one-implementation) or follow the [contributing guide](CONTRIBUTING.md) to test a change.

## ⚖️ License

The source code is licensed under the [Apache License 2.0](LICENSE). The serving runtime builds on [SGLang](https://github.com/sgl-project/sglang) and [SGLang-Omni](https://github.com/sgl-project/sglang-omni). See the [legal notice](LEGAL.md) for guidance on code comments.

## BibTeX

If you use LLaDA3.0-Live in your research, please cite our [technical report (arXiv:2612.44721)](https://arxiv.org/abs/2612.44721).

```bibtex
@article{LLaDA3Live,
  title = {{LLaDA3.0-Live}: Listening, Speaking, and Delegating in Real-Time Full Duplex},
  author = {Haoxing Chen and Kun Chen and Xueyi Chen and Zhiyu Cui and
            Jinjie Gu and Zhangxuan Gu and Yuge Huang and Yilei Jiang and
            Zhenzhong Lan and Hao Li and Jianguo Li and Yuke Li and
            Huabin Liu and Haoxuan Liu and Kaiyang Liu and Jian Liu and
            Lin Liu and Zihang Liu and Yuxuan Lou and Yuxin Ma and
            Guobin Ma and Xiusong Sun and Renhe Sun and Ye Tao and
            Qi Wang and Huanyu Wang and Weiqiang Wang and Lingxiao Wei and
            Jincenzi Wu and Rumeng Wu and Yipeng Xing and Chenyi Yan and
            Kai Yang and Yingtao Zhang and Zhihui Zhang and Yuan Zhou and
            Liwang Zhu and Pengcheng Zhu},
  journal = {arXiv preprint arXiv:2612.44721},
  year = {2026}
}
```
