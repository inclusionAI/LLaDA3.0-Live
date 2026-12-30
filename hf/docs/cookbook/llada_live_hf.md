# LLaDA-Live HF cookbook

Run the Thinker and optional Talker with Transformers and PyTorch. No serving framework is required. The default Thinker decoder is AR greedy. The combined example uses a single BF16-capable NVIDIA GPU. The standalone Talker also supports CPU.

## Install

Start in `hf/` in the combined checkout or in the unpacked HF directory. Run the commands below from the directory containing `run_duplex.py`.

Testing used Linux x86-64, CPython 3.12 and an H20-3e with a driver compatible with the CUDA 13 PyTorch build. Select one physical GPU before launching Python. Both models use logical `cuda:0` even when the selected physical GPU has another index.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hf.txt
python -m pip check
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
```

## Prepare the model

Download a reviewed [model revision](https://huggingface.co/inclusionAI/LLaDA3.0-Live) to a fresh directory. Skip the download for an existing snapshot. The entry points use the [local Thinker](../../llada_live_thinker/) and require no Python files in the Thinker checkpoint directory.

```bash
export MODEL_ROOT=/path/to/LLaDA3.0-Live
HF_HUB_OFFLINE=0 hf download inclusionAI/LLaDA3.0-Live --revision REVISION --local-dir "$MODEL_ROOT"
export MODEL_PATH="$MODEL_ROOT/thinker"
export AUDIO=/path/to/question.wav
```

Keep the weights, tokenizer, processor configuration, chat template, `config.json`, `generation_config.json` and `duplex_protocol.json` together. Direct use of Transformers Auto classes outside this project still requires the Python sources in the complete model release.

The SGLang serving distribution can read this duplex directory directly. Set `DUPLEX_LLADA_LIVE_MODEL` there to the same absolute path as `MODEL_PATH` here.

## Web demo on one GPU

Keep `web/` next to `hf/`. Run from `hf/` after installing the Thinker requirements and preparing the snapshot above. Install the Talker dependencies in the same environment.

```bash
python -m pip install -r requirements-tts.txt
python -m pip check
CUDA_VISIBLE_DEVICES=0 python serve_web.py --model-root "$MODEL_ROOT"
```

Wait for the printed address, then open [the call page](http://127.0.0.1:18884/) on the GPU host. Select **Microphone**, grant access and start a call. Ask for a story, speak over the reply and check that the new answer replaces it. **Audio file** also works without microphone access. To enable **Sample audio** and the speaker echo test, append `--sample "$AUDIO"`. Only use a file you intend to expose to local clients.

The server binds to loopback. It accepts one caller, loads both models on logical GPU 0 and needs no separate serving framework or frontend build. The default is AR greedy. For SelfSpec, append `--mode self_spec` and optionally `--sampling rejection`. Use `--port 18885` to avoid a second demo on the default port. Stop with Ctrl+C.

The shared page uses 400 ms input frames and caps unacknowledged playback at 400 ms. The language menu follows the browser by default. Choose English or Chinese to override it. This changes the controls only. Select a prompt preset before starting or choose **Custom** to open the editor. Echo processing, noise thresholds, delegation and diagnostics are collapsed by default.

If the Thinker misses the duplex end marker, restore a preset and append custom instructions to it. Replacing the entire prompt with an unrelated sentence can break the protocol.

HF previews task instructions locally and never calls a provider. Call recordings stay in the browser. Download them before refreshing. The page uses `/api/status` and `/api/conversation`. The [Thinker-only socket](#local-websocket) uses a different protocol.

## Apple silicon with MLX

`llada_live_mlx/` runs the Thinker and Talker on the GPU of an Apple silicon Mac. It reads the same snapshot, so no weight conversion is needed. Use a separate environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mlx.txt
python serve_web.py --model-root "$MODEL_ROOT"
```

Open [the call page](http://127.0.0.1:18884/) on the same Mac. To replay a recording instead, stop the demo with Ctrl+C and run:

```bash
python run_duplex.py --model-root "$MODEL_ROOT" --audio "$AUDIO" --output reply.wav
```

`serve_web.py`, `run_duplex.py` and `hf_duplex.py` select MLX on a Mac where it is installed and PyTorch elsewhere. Override this with `--backend torch` or `--backend mlx`. The MLX backend decodes greedy AR only. SelfSpec and rejection sampling still need the PyTorch backend and an NVIDIA GPU.

One 12-minute call with the web demo on an M1 Max with 64 GB kept up with real time. All 1,800 Thinker steps finished within the 400 ms budget, with a median of 163 ms, a 95th percentile of 305 ms and a maximum of 359 ms. Playback of 357 seconds of speech had one gap of 79 ms. Step time grows with the context. The median rose from 144 ms in the first minute to 177 ms in the twelfth. That call used `--capacity 65536`. Shorter calls also ran in real time on an M5 Pro with 48 GB.

The process used 22 to 27 GB during the 12-minute call. Leave about 28 GB of memory free. When other applications fill the memory, macOS swaps out part of the weights and the first steps of a call can take seconds. Loading a model limits the MLX buffer cache to 2 GB so that memory stays flat on long calls.

The default context of 32,768 tokens lasts roughly 9 to 11 minutes, since quiet chunks use tokens too. The call then ends and asks the caller to start a new one. Pass a larger `--capacity` to `serve_web.py` for longer calls. The attention cache takes about 2 GB per 32,768 tokens.

The Thinker and the Talker language model run in the BF16 of the checkpoint. Expert routing, the recurrent state and the waveform decoder use FP32. On M5 GPUs, MLX multiplies FP32 matrices at [reduced precision](https://github.com/ml-explore/mlx/issues/3534) by default. The package sets `MLX_ENABLE_TF32=0` on import to keep full precision, unless you set the variable yourself.

To compare the Talker with the PyTorch implementation, run the checkpoint test. It replays the same random draws through both in FP32, with PyTorch on the CPU.

```bash
python -m pip install pytest
LLADA_LIVE_TALKER="$MODEL_ROOT/talker" python -m pytest -q tests/test_mlx.py
```

## Run both models on one GPU

```bash
python -m pip install -r requirements-tts.txt
python run_duplex.py --model-root "$MODEL_ROOT" --audio "$AUDIO" --output reply.wav
```

Use an unused WAV output path. The script replays the first spoken reply and streams its text to the Talker. It forwards only spoken token IDs, waits for complete UTF-8 characters and stops feeding text at the turn boundary or interruption. It runs as fast as the local models allow and writes a reply file. The loopback WebSocket below returns Thinker events only. For a live conversation, use the [Web demo](#web-demo-on-one-gpu). Use `--language english` for English speech.

On one H20-3e a short Mandarin reply used about 26.8 GiB of peak allocated PyTorch memory with both models resident. Leave headroom for the driver, allocator and longer sequences. Very long, repetitive enumerations can contain pronunciation or omission errors. Validate the audio on your own workload.

## Run a call

```bash
python hf_duplex.py --model "$MODEL_PATH" --audio "$AUDIO"
python hf_duplex.py --model "$MODEL_PATH" --audio "$AUDIO" --mode self_spec
python hf_duplex.py --model "$MODEL_PATH" --audio "$AUDIO" --mode self_spec --sampling rejection --seed 42
```

The CLI resamples audio to mono 16 kHz, pads the last chunk and appends 20 quiet chunks by default. Increase `--tail` for long replies. Use `--system-prompt /path/to/prompt.txt` to override the default for a call.

Each JSON line represents one 400 ms decision. Use `state` for the interaction state, `text` for speech, `turn_eos` for turn boundaries and `delegations` for completed tasks. Tags may span several chunks. The parser withholds task text from speech, including malformed opening chunks. The caller owns task execution. Treat `raw`, token IDs and the task contents as private data.

### Prompt presets

The default `delegate` prompt comes from `duplex.system_prompt` in the Thinker configuration. Use `--prompt-preset para` for speech with expressive and dialect tags. Before synthesis starts, both replay and the Web demo select one Talker instruction from the tags on the first spoken fragment. Dialect takes priority over emotion, followed by delivery style. Untagged replies use the default voice settings.

Use `--prompt-preset gui` with `hf_duplex.py` to inspect direct task requests. GUI can return only a delegation, so the spoken-reply example accepts only `delegate` and `para`. The CLI emits task events without executing them. Use either a preset or a custom prompt file.

```bash
python hf_duplex.py --model "$MODEL_PATH" --audio "$AUDIO" --prompt-preset gui
python run_duplex.py --model-root "$MODEL_ROOT" --audio "$AUDIO" --prompt-preset para --output expressive.wav
```

## Decoding options

The default `ar` mode uses greedy decoding. SelfSpec is opt-in. Both SelfSpec modes use the same weights as AR.

| Decoder | CLI | Python session arguments |
| --- | --- | --- |
| AR greedy | No flags | `new_duplex_session()` |
| SelfSpec greedy | `--mode self_spec` | `new_duplex_session(mode="self_spec")` |
| SelfSpec rejection | `--mode self_spec --sampling rejection` | `new_duplex_session(mode="self_spec", sampling="rejection")` |

Rejection sampling applies to spoken text during responses and backchannels. The first state, control boundaries and private task text remain greedy. Each session owns its random generator and spoken-token history. A turn boundary, a listen state or a protocol error clears the history. The proposal and target are filtered separately. Verification accepts a contiguous prefix and samples from the positive residual on the first rejection. A fully accepted proposal gets a bonus token from the target. Only emitted tokens enter the retained cache.

| Option | Python keyword | Default |
| --- | --- | --- |
| `--temperature` | `temperature` | 0.30 |
| `--top-k` | `top_k` | 10 |
| `--top-p` | `top_p` | 0.90 |
| `--repetition-penalty` | `repetition_penalty` | 1.05 |
| `--history-window` | `history_window` | 128 spoken tokens |
| `--seed` | `seed` | Random per session |

Use a fixed seed for regression tests. Same-seed calls on the same stack should reproduce sampled decisions for identical inputs and prompts. They need not match greedy output. Check `stats.sampling`, `stats.sampled_rounds` and `stats.corrections` to distinguish mode selection from actual correction events. Non-speaking chunks can have zero sampled rounds.

## Python API

```python
import os
import numpy as np
from hf_duplex import load_model, load_tokenizer

path = os.environ["MODEL_PATH"]
tokenizer = load_tokenizer(path)
model = load_model(path)

with model.new_duplex_session(tokenizer, mode="ar") as call:
    frame = np.zeros(6400, dtype=np.float32)
    result = call.step(frame)
    print(result["state"], result["text"], result["delegations"])
```

Replace the quiet frame with successive normalized mono frames, including pauses. Call `step` in order on one session. Each session owns its text and recurrent caches, eight chunks of left audio history and protocol state. The default capacity is 32,768 tokens. Open a new session when the cache fills. For a completed background task, use `call.step(frame, prefix=formatted_event)` once. The caller supplies the event format expected by the checkpoint.

The text decoder retains a clean prefix and runs eagerly. To capture audio encoder graphs, call `model.prepare_duplex_audio()` before opening sessions. Ordinary prompt generation also supports CUDA Graphs. See the [model card](https://huggingface.co/inclusionAI/LLaDA3.0-Live/blob/main/thinker/README.md) for single-turn audio input.

## Local WebSocket

```bash
python hf_duplex.py --model "$MODEL_PATH" --mode self_spec --sampling rejection --port 18777
```

Connect a non-browser client to `ws://127.0.0.1:18777`. Wait for the server to finish warmup. The service accepts up to four resident sessions by default and serializes GPU calls. This is a reference interface with no multi-user access control or throughput guarantee.

1. Send `{"type":"start"}` with an optional `system_prompt`. Wait for `ready`.
2. Send 25,600 bytes of little-endian float32 PCM per binary message. Read one JSON decision per frame.
3. Optionally send `{"type":"prefix","text":"..."}` before the next frame. It is consumed once.
4. Send `{"type":"end"}` to close the call.

From another shell with the environment activated, run `python benchmarks/verify_socket.py --audio "$AUDIO"` to interleave speech and silence over two connections.

## Validation

```bash
python -m pip install pytest
LLADA_LIVE_MODEL="$MODEL_PATH" LLADA_LIVE_AUDIO="$AUDIO" LLADA_LIVE_TALKER="$MODEL_ROOT/talker" python -m pytest -q tests
python benchmarks/verify_selfspec_hf.py --model "$MODEL_PATH" --audio "$AUDIO" \
  --output validation.json --duplex
```

Run `python -m pytest -q tests` without the model variables to test a small CPU Thinker, checkpoint round trips, the streaming parser and sampling. The optional Talker reference test uses the original custom model code from a reviewed Talker snapshot. The GPU regression checks strict model loading, tokenizer IDs, AR and SelfSpec token equality for the sample, ordinary generation with and without CUDA Graphs, retained cache boundaries, Left8 eviction and reset. It assumes the reference 400 ms, five-text-token protocol. A different checkpoint can change the generated tokens and first-silence behavior.

### Benchmark all three decoders

Use a single visible GPU. The benchmark decodes a preloaded recording as fast as possible, with no network, real-time sleeps, TTS or backend work. It warms each decoder, opens a separate session for every run, rotates the mode order on repeats and synchronizes the GPU before and after each step. The audio encoder uses CUDA Graphs by default. Pass `--no-audio-graph` to measure the eager path.

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/benchmark_duplex.py \
  --model "$MODEL_PATH" --audio "$AUDIO" --chunks 84 \
  --repeats 3 --seed 42 --output benchmark.json
```

For multiple recordings supply one chunk count per WAV in the same order. The runner truncates or pads with silence to exactly that count. Use the same audio, prompt, capacity and graph settings for every mode. The default report omits transcripts. Add `--text` only for approved data.

- `setup_ms` measures opening a warmed session and prefilling its prompt. `opening` measures the first two steps separately.
- `summary` reports all chunks, quiet states, chunks with spoken text and full five-text-token chunks. Inspect these groups separately. Mixed averages depend heavily on the amount of silence.
- `rtf` is mean step time divided by 400 ms. `late` counts steps taking at least 400 ms. A low mean alone does not establish real-time operation.
- `text_tokens_per_second` uses spoken IDs and measured compute time. `output_tokens_per_second` includes control and private tokens. Neither measures the rate at which a caller hears speech.
- `accepted_per_verify` counts committed draft tokens per verification round, excluding the anchor and correction or bonus. Inspect `protocol_errors` and content separately from timing.

## Streaming Talker

Use the `talker/` subdirectory from the same revision. Its single safetensors file includes the 28-layer Talker, temporal MTP, feedback and waveform decoder. The streaming runtime reads speaker IDs and generation settings from its configuration and uses the tokenizer in that directory. For standalone reference generation see the [Talker model card](https://huggingface.co/inclusionAI/LLaDA3.0-Live/blob/main/talker/README.md).

### Install and synthesize

For a Talker-only installation, create a fresh environment and install PyTorch for the target device. Testing used CPython 3.12 and PyTorch 2.13.0 on Linux. The combined Thinker installation already includes PyTorch. Both setups need the following extra step from the HF directory.

```bash
python -m pip install -r requirements-tts.txt
python -m pip check
export TALKER="$MODEL_ROOT/talker"
python -m llada_live_tts --model "$TALKER" --language English \
  --text "Hello, nice to meet you." --out hello.wav
```

The default `--device auto` selects `cuda:0` when CUDA is available and CPU otherwise. Use `--device cpu` to force CPU synthesis. Options include `--seed`, `--speaker`, `--instruct`, `--threads`, `--no-tn` and `--warm`. The last option caches the speaker prefix and excludes that work from timing. The CLI writes mono 24 kHz PCM16. Its JSON summary includes time to first audio, real-time factor (RTF), inter-frame gaps, KV compactions, stop counters. It fails if synthesis stops before EOS.

### Stream speech in Python

```python
import os
from contextlib import closing
import soundfile as sf
from llada_live_tts import LLaDA3LiveTalker

voice = LLaDA3LiveTalker.from_pretrained(os.environ["TALKER"])
voice.prewarm(language="English")
stats = {}
parts = iter(["Hello, ", "nice to meet you."])
with closing(voice.synthesize_stream(parts, language="English", stats_out=stats)) as stream:
    with sf.SoundFile("stream.wav", "w", 24000, 1, subtype="PCM_16") as output:
        for pcm in stream:
            output.write(pcm)
print(stats)
```

Each yield is a mono float32 frame of 1,920 samples (80 ms). Pass a full string for automatic language selection, optional Chinese number normalization, sentence segmentation and KV compaction. For live input, supply an iterator of already normalized, nonempty text fragments and set the language explicitly. The generator consumes fragments lazily. Tokenization boundaries follow the fragments. Live Mandarin uses sentence or enumeration (、) boundaries after the target length, with one fragment of lookahead at a boundary to distinguish segment EOS from utterance EOS. The first fragment can play immediately. English iterators remain a single segment. Prefer complete words or short phrases. An empty or blocked producer can delay the next frame.

For a duplex client, pass only the Thinker’s spoken `text` field. Keep control tokens, task content and raw model output out of the speech stream. To interrupt, unblock the producer, close the iterator from the consumer and discard queued PCM. Create a new stream for the next turn. Use one active stream per model instance. This example does not provide the batched server, token-ID router or browser player.

### Reproduce the long Mandarin test

Run this snippet from the checkout with `TALKER` set. Change `device` to `"cpu"` to test the CPU path. Both implementations preserve the fixed KV prefix and rotate only the shifted keys. CUDA gathers the layers together. CPU gathers each tensor separately to avoid a second full-history copy.

```python
import os
import time
import numpy as np
import soundfile as sf
import torch
from llada_live_tts import LLaDA3LiveTalker

device = "cuda"
torch.set_num_threads(6)
voice = LLaDA3LiveTalker.from_pretrained(os.environ["TALKER"], device=device)
voice.prewarm(language="chinese")
opts = dict(language="chinese", seed=43)
list(voice.synthesize_stream("你好，欢迎体验语音合成。", **opts))
text = "清晨的第一缕阳光照进了窗子，小猫从沙发上跳下来，伸了一个懒腰。它走到院子里，看见树上有两只小鸟正在唱歌。远处的山坡上开满了五颜六色的花，微风吹过，空气中带着淡淡的清香。今天是星期天，我们准备沿着河边的小路，去公园散步。到了公园门口，我看见卖风筝的老爷爷，正把一只蓝色的蝴蝶放上天空。" * 2
for width in (0, 1, 7, 16):
    source = text if not width else (
        text[i:i + width] for i in range(0, len(text), width)
    )
    metrics, pcm, times = {}, [], []
    start = time.perf_counter()
    for frame in voice.synthesize_stream(source, stats_out=metrics, **opts):
        times.append(time.perf_counter() - start)
        pcm.append(frame)
    elapsed = time.perf_counter() - start
    samples = np.concatenate(pcm).reshape(-1)
    assert np.isfinite(samples).all() and samples.size == 1920 * len(pcm)
    assert metrics["eos"] and metrics["evictions"] > 0
    assert not metrics["silence_early_stops"] and not metrics["forced_chunk_advances"]
    print(width, elapsed / (0.08 * len(pcm)), times[0] * 1000,
          np.percentile(np.diff(times) * 1000, 99))
    sf.write(f"{device}-{width}.wav", samples, 24000)
```

The output columns are fragment size (zero means a complete string), RTF, first frame in milliseconds, P99 gap in milliseconds. Different tokenization or devices can change the audio. Listen to both repetitions or transcribe them to check coverage. EOS alone cannot confirm that the second half was spoken.

On one H20-3e the complete string produced 56.32 seconds of audio in 21.28 seconds (median over four warmed runs). RTF was 0.378. The 1-, 7- and 16-character streams reached RTF 0.377–0.381 with 30–32 ms to first audio. Six Xeon Platinum 8575C threads took about 98 seconds for 56.96 seconds of audio from the complete string. These measurements exclude model load, WAV writes, microphone input, Thinker inference and playback.

## Check a source release

Run from a clean checkout after committing the changes to distribute. Check the unpacked source archive. The source check rejects extra local files, symlinks and private paths. Supply additional sensitive strings in a local file outside the release via `--deny-file`.

```bash
stage=$(mktemp -d)
git -C "$(git rev-parse --show-toplevel)" archive --format=tar.gz -o "$stage/llada-live-hf.tar.gz" HEAD hf web
mkdir "$stage/source"
tar xzf "$stage/llada-live-hf.tar.gz" -C "$stage/source"
python -B scripts/verify_release.py --source "$stage/source/hf"
```
