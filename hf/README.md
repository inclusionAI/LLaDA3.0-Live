<p align="center">
  <img src="../assets/teams.png" width="440" alt="Ant Group, Inclusion AI, LLaDA and Venus">
</p>

<h1 align="center">LLaDA3.0-Live · Transformers</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44721"><img src="https://img.shields.io/badge/Technical%20Report-2612.44721-b5212f.svg?logo=arxiv&amp;logoColor=white" alt="Technical Report on arXiv (2612.44721)"></a>
  <a href="https://www.inclusion-ai.org/LLaDA-Research/blog/llada3-live/"><img src="https://img.shields.io/badge/Blog-00857C.svg?logo=readme&amp;logoColor=white" alt="Blog"></a>
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live" title="Hugging Face weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-LLaDA3.0--Live-yellow" alt="Hugging Face weights"></a>
  <a href="https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live" title="ModelScope weights"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Checkpoint-LLaDA3.0--Live-624aff" alt="ModelScope weights"></a>
  <br>
  <a href="#talk-on-one-gpu"><img src="https://img.shields.io/badge/Quick%20Start-Web%20Demo-1677ff" alt="Quick start with the web demo"></a>
  <a href="#model-architecture"><img src="https://img.shields.io/badge/Model-Architecture-0f897d" alt="Model architecture"></a>
  <a href="docs/cookbook/llada_live_hf.md"><img src="https://img.shields.io/badge/Inference-Cookbook-7254d8" alt="Inference Cookbook"></a>
  <a href="#bibtex"><img src="https://img.shields.io/badge/Cite-BibTeX-b5212f" alt="BibTeX"></a>
</p>

Run a full-duplex conversation in Chinese or English on one GPU with Transformers and PyTorch. The Thinker keeps listening as the Talker speaks. The web demo can preview a task request while you continue talking.

## ✨ Highlights

- 🎙️ **Full-duplex conversation.** LLaDA3.0-Live scored **94.3/100** on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark. On Full-Duplex-Bench v1.5, it stopped speaking **600 ms** after an interruption began and replied **990 ms** after it ended, on average.
- 🤖 **Asynchronous delegation.** In the [Skydive-like PoC](../examples/agent_venus/README.md), you can give [Agent-Venus](https://github.com/inclusionAI/Agent-Venus) new instructions by voice while it works on your desktop. LLaDA3.0-Live achieved **53.0% Pass@1** on [Full-Duplex-Bench v3](#full-duplex-benchmarks) with each of three backends.
- ⚡ **Self-speculative decoding.** The Thinker drafts tokens with block diffusion and verifies them autoregressively on the same backbone. The self-speculative variant averaged **2.63 tokens per forward pass**.
- 🔊 **Expressive speech.** The Talker streams **24 kHz** audio with control over pitch, speaking rate, loudness, emotion, dialect, and nonverbal sounds. It produced its first frame about **10 ms** after synthesis began.

![LLaDA3.0-Live and seven baselines on audio, reasoning, recognition, conversation, delegation, and synthesis benchmarks.](../assets/figure-1-benchmarks.png)

*Figure 1. General capabilities (left) and full-duplex interaction (right). Dark blue bars show LLaDA3.0-Live. Longer bars indicate better performance.*

## Talk on one GPU

Run the example on Linux with Python 3.12 and a BF16-capable NVIDIA GPU. In the combined checkout, run `cd hf` first. In a standalone archive, start in the directory containing this README. Keep [`web/`](../web/) beside `hf/`.

Replace `YOUR_REVIEWED_COMMIT_HASH` with a reviewed [checkpoint revision](https://huggingface.co/inclusionAI/LLaDA3.0-Live/commits/main). If you already have a [complete snapshot](docs/cookbook/llada_live_hf.md#prepare-the-model), set `MODEL_ROOT` to its path and run the `python serve_web.py` command directly after installation.

```bash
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

The default decoder is greedy autoregressive (AR). For self-speculative decoding, add `--mode self_spec` to the [web demo](docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu) command. Add `--sampling rejection` for speech-only rejection sampling.

### Talk on a Mac

On Apple silicon the same demo runs on [MLX](https://github.com/ml-explore/mlx) and needs no NVIDIA GPU. Install one requirements file instead of the two above, then start the demo with the same command.

```bash
python -m pip install -r requirements-mlx.txt
python serve_web.py --model-root "$MODEL_ROOT"
```

See [Apple silicon with MLX](docs/cookbook/llada_live_hf.md#apple-silicon-with-mlx) for memory use, measured speed and limits.

### Replay a recording

Stop the web demo with Ctrl+C to free the GPU. In the same shell, replace `question.wav` with a 16 kHz mono recording and choose an unused output path.

```bash
python run_duplex.py --model-root "$MODEL_ROOT" --audio question.wav --output reply.wav
```

The script saves the first spoken reply as a 24 kHz WAV file. For English output, append `--language english`.

To inspect text events without synthesizing audio, run the Thinker on its own.

```bash
python hf_duplex.py --model "$MODEL_ROOT/thinker" --audio question.wav
```

### Synthesize speech from text

To try the Talker on its own, run this command in the same environment. It writes 24 kHz mono audio to `hello.wav`.

```bash
python -m llada_live_tts --model "$MODEL_ROOT/talker" --language English \
  --text "It's eighteen degrees in Hangzhou." --out hello.wav
```

## Model Architecture

The encoder converts each 400 ms chunk of 16 kHz mono audio into five embeddings. The **Thinker** processes them with a **7.9B** mixture-of-experts backbone that activates **1.3B parameters per token**. The **Talker** converts reply text into 80 ms audio frames, while the runtime routes validated task requests to an external agent.

![Thinker routes speech text to Talker and requests to a backend. The next panels show draft verification and a weather lookup during a conversation.](../assets/figure-2-architecture.png)

*Figure 2. [Thinker–Talker architecture (a)](../assets/architecture.png), [self-speculative decoding (b)](../assets/decoding.png), and [a weather lookup during a live conversation (c)](../assets/weather.png).*

## Full-Duplex Benchmarks

![LLaDA3.0-Live scores 94.3 out of 100 on conversational dynamics and 53.0% Pass@1 on task delegation. Mean turn-taking, stop, and post-interruption reply times are 0.73, 0.60, and 0.99 seconds.](../assets/duplex-benchmarks.png)

*The upper panels show the top nine results per benchmark. LLaDA3.0-Live scored 53.0% Pass@1 on Full-Duplex-Bench v3 with each backend (Qwen3.5-9B, DeepSeek4.1-Flash, and Ling3.2-Flash). Hosted API latencies exclude measured network round-trip time.*

## Python API and Guides

The local entry points use the [Thinker model](llada_live_thinker/modeling_llada_live.py), [processor](llada_live_thinker/processing_llada_live.py), [session](llada_live_thinker/duplex_llada_live.py), and [decoder](llada_live_thinker/decoding_llada_live.py) in this source tree. They load weights and tokenizer data from `$MODEL_ROOT/thinker`. You can use the same checkpoint for text chat, audio transcription, and full-duplex calls.

Import the streaming Talker with `from llada_live_tts import LLaDA3LiveTalker`. Its checkpoint lives in `$MODEL_ROOT/talker`.

| Task | Guide |
| --- | --- |
| Use Transformers Auto classes directly from the full model snapshot | [Model card](https://huggingface.co/inclusionAI/LLaDA3.0-Live/blob/main/thinker/README.md#load-once) |
| Check the model directory or select a decoder | [HF cookbook](docs/cookbook/llada_live_hf.md) |
| Stream microphone frames | [Python API](docs/cookbook/llada_live_hf.md#python-api) |
| Serve duplex events locally | [WebSocket](docs/cookbook/llada_live_hf.md#local-websocket) |
| Run both models on a Mac | [MLX](docs/cookbook/llada_live_hf.md#apple-silicon-with-mlx) |
| Stream speech on CUDA or CPU | [Talker](docs/cookbook/llada_live_hf.md#streaming-talker) |
| Check a source archive | [Release checks](docs/cookbook/llada_live_hf.md#check-a-source-release) |

Review custom code before using the Transformers Auto classes. The inference source is distributed under the [Apache License 2.0](LICENSE).

To include the figures in a standalone source export, keep `assets/` alongside `hf/` and `web/`.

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
