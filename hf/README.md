# LLaDA-Live · Transformers

The [Thinker source](llada_live_thinker/) includes the [model](llada_live_thinker/modeling_llada_live.py), [processor](llada_live_thinker/processing_llada_live.py), [streaming session](llada_live_thinker/duplex_llada_live.py) and [decoder](llada_live_thinker/decoding_llada_live.py).

Use the same Thinker checkpoint for text chat, audio transcription and 400 ms duplex decisions. The optional streaming MTP Talker is available as `from llada_live_tts import LLaDA3LiveTalker`. Both run on the first visible NVIDIA GPU. AR greedy is the default. Self-Spec supports greedy verification and speech-only rejection sampling.

## Talk on one GPU

In the combined repository, run `cd hf` first. In a standalone archive, start in the directory containing this README.

Download the [paired model snapshot](https://huggingface.co/inclusionAI/LLaDA3.0-Live) outside the checkout. Local entry points load the Thinker classes from `llada_live_thinker` and read the checkpoint and tokenizer data from `$MODEL_ROOT/thinker`. For required files, see [Prepare the model](docs/cookbook/llada_live_hf.md#prepare-the-model). The repository contains inference code only.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hf.txt -r requirements-tts.txt
export CUDA_VISIBLE_DEVICES=0
export MODEL_ROOT=/path/to/LLaDA3.0-Live
export MODEL_PATH="$MODEL_ROOT/thinker"
export TALKER="$MODEL_ROOT/talker"
python serve_web.py --model-root "$MODEL_ROOT"
```

Open [the call page](http://127.0.0.1:18884/). Keep [web/](../web) beside this directory. The [Web demo](docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu) supports one caller, local recording and task preview.

For file replay, set `AUDIO` to a local WAV path and run `python run_duplex.py --model-root "$MODEL_ROOT" --audio "$AUDIO" --output reply.wav`. This example writes the first spoken reply as a 24 kHz WAV. It replays a recording without real-time pacing. For text events alone, run `python hf_duplex.py --model "$MODEL_PATH" --audio "$AUDIO"`.

| Task | Guide |
| --- | --- |
| Use Transformers Auto classes directly from the full model snapshot | [Model card](https://huggingface.co/inclusionAI/LLaDA3.0-Live/blob/main/thinker/README.md#load-once) |
| Check the model directory or select a decoder | [HF cookbook](docs/cookbook/llada_live_hf.md) |
| Stream microphone frames | [Python API](docs/cookbook/llada_live_hf.md#python-api) |
| Serve duplex events locally | [WebSocket](docs/cookbook/llada_live_hf.md#local-websocket) |
| Stream speech on CUDA or CPU | [Talker](docs/cookbook/llada_live_hf.md#streaming-talker) |
| Check a source archive | [Release checks](docs/cookbook/llada_live_hf.md#check-a-source-release) |

Review any custom model code before loading it.
