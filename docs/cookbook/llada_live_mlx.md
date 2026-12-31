# LLaDA3.0-Live · MLX cookbook

Use this experimental path to replay a WAV file, inspect duplex decisions and
generate speech on a Mac with Metal. The Thinker, audio tower, Talker,
temporal predictor and waveform decoder run in MLX. The runner shares the HF
protocol parser and prompt resolver. Keep `hf/llada_live_thinker/` in the
checkout. It imports neither PyTorch nor Transformers.

For an interactive microphone, the Web UI, Linux, NVIDIA GPUs or CPU
inference, use the [llama.cpp cookbook](llada_live_gguf.md). The MLX path
supports one conversation, AR greedy Thinker decoding and sampled speech.
It reports delegation events without executing tasks. It does not provide
a live microphone, playback, echo cancellation or a Web server.

## Environment

Run from the source checkout. Use native arm64 Python 3.11 or 3.12 on
macOS with a compatible MLX wheel. The following commands use the same
GGUF reader revision as the [native bridge](llada_live_gguf.md#build).
Only the Python reader is needed. Skip the clone if this revision is
already available.

```bash
python3.11 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install numpy==1.26.4 tqdm pyyaml requests
export LLAMA_CPP="$PWD/../llama.cpp-live"
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
git -C "$LLAMA_CPP" checkout --detach cf8334daa97a30a5ec5bae9c16469afbf5999e58
export PYTHONPATH="$LLAMA_CPP/gguf-py"
python gguf/test_mlx.py
```

For conversion alone you can stop here on any little-endian CPU host.
On the Mac that runs replay, also install the inference dependencies.

```bash
python -m pip install mlx==0.32.5 tokenizers==0.22.1 scipy==1.17.1 soundfile==0.14.0
python -m pip check
python -c 'import mlx.core as mx; assert mx.metal.is_available()'
```

## Prepare one cache

Use a [GGUF snapshot](llada_live_gguf.md#get-the-weights) with the same
revision for every component. Set `GGUF_ROOT` to its local directory.
Use the following files.

- `LLaDA3.0-Live-Thinker-BF16.gguf` and `thinker/audio.gguf` for conversion
- `thinker/config.json` and `thinker/tokenizer.json` for replay
- For speech, `talker/config.json`, `talker/tokenizer.json` and one of
  `talker/talker-Q4_0.gguf`, `talker/talker-Q4_0_MTP.gguf` or
  `talker/talker-Q8_0.gguf`

```bash
export GGUF_ROOT=/path/to/LLaDA3.0-Live-GGUF
export CACHE="$HOME/.cache/llada-live/thinker-bf16.npz"
python gguf/mlx_live/prepare.py --model-root "$GGUF_ROOT" --cache "$CACHE"
```

The converter writes about 5.6 GB. It restores the per-head MLA layout,
combines the routed gate and up projections and converts GGML tensors to
MLX affine groups of 64. Experts use four bits, large dense projections
and vocabulary tables use eight, and small tensors use FP16. This is
a new quantization. Prefer the BF16 source. With limited download space
you can select a compact source, for example `--profile Q4_K_M`. That
applies a second lossy quantization and produces the same cache size.

Copy the finished NPZ and runtime files to the target Mac if you converted
elsewhere. Use a new cache path when changing the source model. Load
only trusted local caches. The Talker loads GGUF directly, rearranging
Q4_0 and Q8_0 codes into MLX order without fitting new scales.

## Replay and measure

```bash
export AUDIO=/path/to/question.wav
python gguf/run_mlx.py --model-root "$GGUF_ROOT" --cache "$CACHE" \
    --audio "$AUDIO" --tail 16
python gguf/run_mlx.py --model-root "$GGUF_ROOT" --cache "$CACHE" \
    --audio "$AUDIO" --tail 16 --output reply.wav --talker-profile Q4_0 --paced
```

The first command runs the Thinker alone. The second interleaves decisions
with up to five 80 ms speech frames per input block. The WAV contains
concatenated 24 kHz mono assistant speech, without wall-clock gaps. A
`listen` event discards unrendered speech. A backchannel leaves it queued.
A delegation boundary closes the spoken acknowledgement. Already written
samples remain in the output. Use `--prompt` for a custom system message
and `--language english` for an English voice prefix.

Each JSON event contains the raw protocol, parsed text, delegation fields
and Thinker stage times. `step_ms` excludes speech synthesis. With
`--paced`, `decision_lag_ms` runs from the scheduled arrival of a 400 ms
block until its decision, including delays from previous synthesis.
Growing lag indicates that the machine cannot keep up. Include cold-start
costs separately when reporting steady-state performance. A generated
WAV alone does not establish real-time performance.

- `--context` sets the Thinker token capacity including the prompt.
  `--voice-context` sets the per-utterance speech capacity including
  the codec prefix. Increase these for longer recordings. A full cache
  stops replay to avoid overwriting history.
- `--tail` appends silent 400 ms blocks for the model to finish its turn.
  Increase it if the recording ends while the assistant is speaking.
- `--cache-mb` limits the MLX allocator cache only. By default MLX chooses
  its own limit. The model, KV states, compiled programs and operating
  system also need memory.
- For tight memory budgets, add `--staged` to a command with `--output`
  and omit `--paced`. This offline mode releases the Thinker before
  loading speech weights and replays the recorded events in order.
  The mixed Talker is the smallest supported speech profile.
