# LLaDA3.0-Live · GGUF cookbook

Run one local caller with AR greedy decoding. Upstream llama.cpp handles
the language model. Native GGML graphs run the Left8 audio encoder,
projector, streaming Talker, temporal predictor and waveform decoder.
Python handles the protocol, tokenization, NumPy log-mel features, speech
sampling and audio I/O. Inference works without PyTorch, Transformers,
Triton or SGLang. Keep the shared `hf/` and `web/` source directories
alongside `gguf/`. Only the GGUF snapshot is required for inference.

For a first call, [build the bridge](#build), [download one combination](#get-the-weights)
and [start the demo](#run-offline). The [model card](../../gguf/model-card.md)
compares profiles. Profiling, calibration and conversion are optional.

## Build

Use Python 3.12, Git, a C++17 compiler, CMake and Ninja. Install the
CUDA toolkit including nvcc for NVIDIA. Run from the repository root.

```bash
python3.12 -m venv .venv-gguf
source .venv-gguf/bin/activate
python -m pip install -r gguf/requirements.txt
python -m pip check

export LLAMA_CPP="$PWD/../llama.cpp-live"
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
git -C "$LLAMA_CPP" checkout --detach cf8334daa97a30a5ec5bae9c16469afbf5999e58
export PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py"
export CUDA_VISIBLE_DEVICES=0
cmake -G Ninja -S gguf -B gguf/build -DLLAMA_CPP="$LLAMA_CPP" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build gguf/build --target live -j8
python gguf/test_ggml.py
python gguf/test_startup.py
```

For cross-compilation replace `native` with the target CUDA architecture. For CPU only, replace the CUDA options with
`-DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF`. Use a fresh build directory when
changing backends. The shared library in `gguf/` links to libraries under
the build directory. Keep both. In a new shell restore the environment,
including the two paths in `PYTHONPATH`. The pinned revision provides the
extended batch API, BailingMoE3 implementation and matching GGUF Python
tools. No upstream patch is required.

### Metal and Vulkan

Use the same checkout, Python environment and pinned llama.cpp revision.
Choose one of the following builds in place of the NVIDIA build. Each
writes the active `liblive` in `gguf/`. Rebuild after switching backends.

**Metal on macOS** uses native arm64 Python and the Xcode command line tools.
The bridge uses the first enumerated Metal device if a headless session has
no system default. This fallback is scoped to the Metal device translation
unit and leaves the upstream tree untouched. Speech runs on Metal as well.
See [Native MLX](llada_live_mlx.md) for the separate MLX implementation.

```bash
cmake -G Ninja -S gguf -B gguf/build-metal -DLLAMA_CPP="$LLAMA_CPP" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_CUDA=OFF
cmake --build gguf/build-metal --target live -j4
python gguf/run.py --list-devices
```

**Vulkan on Linux** needs a working Vulkan driver, the loader, SDK headers
including Vulkan-Hpp, and CMake 3.22.1 or newer. The pinned GGML build
downloads and builds Shaderc and its dependencies. For an offline build
point `-DGGML_VULKAN_SHADERC_SOURCE_DIR` at a populated Shaderc checkout.
Allow time for first-use shader compilation. Driver capabilities and limits
vary. On Vulkan the Talker reads a single mapped text embedding row at a
time to avoid large storage buffer bindings. Speech matrix multiplications
request FP32 accumulation.

```bash
cmake -G Ninja -S gguf -B gguf/build-vulkan -DLLAMA_CPP="$LLAMA_CPP" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=ON
cmake --build gguf/build-vulkan --target live -j4
python gguf/run.py --list-devices
```

If device enumeration looks wrong, check which shared libraries the bridge
loads. An older build on `LD_LIBRARY_PATH` can mask the intended backend.
Mesa software Vulkan is useful for compatibility checks only. A physical
GPU and driver should be benchmarked before relying on real-time playback.

## Get the weights

Use a local copy of the **GGUF** repository. Select one root file and the
two component directories. The Q4_K_M + Q5_0 example uses about 9.4 GB
of disk space. Runtime memory also includes context and working buffers.

```text
LLaDA3.0-Live-GGUF/
  LLaDA3.0-Live-Thinker-Q4_K_M.gguf
  thinker/   audio.gguf or audio-Q8_0.gguf, config.json, tokenizer files, chat template
  talker/    talker-Q5_0.gguf, config.json, tokenizer files
```

Download the weights from [Hugging Face](https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF) or [ModelScope](https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live-GUFF).
For the Hugging Face CLI example below, install `huggingface_hub` and set `REVISION` to a reviewed commit hash.
Skip the download if the files are already local.

```bash
export GGUF_ROOT=/path/to/LLaDA3.0-Live-GGUF
export PROFILE=Q4_K_M
export VOICE=Q5_0
export ENCODER=audio.gguf
hf download inclusionAI/LLaDA3.0-Live-GUFF --revision "$REVISION" --local-dir "$GGUF_ROOT" \
    --include "LLaDA3.0-Live-Thinker-$PROFILE.gguf" "thinker/$ENCODER" \
    "thinker/*.json" "thinker/*.jinja" "talker/*.json" "talker/talker-$VOICE.gguf"
```

The commands above select the original encoder and Q5_0 Talker. For the
[compact setup](#automatic-placement-and-startup-check), set `ENCODER=audio-Q8_0.gguf`
and `VOICE=Q4_0_MTP` **before** running `hf download`. Pass `--audio-profile Q8_0`
at runtime whenever you select that encoder.

| Profile | Language file (GB) | Precision |
| --- | ---: | --- |
| Q3_K_M | 4.53 | Smallest, test turn quality carefully |
| Q4_K_S | 4.96 | Compact four-bit |
| Q4_K_M | 5.22 | Default |
| Q5_K_S | 5.80 | Compact five-bit |
| Q5_K_M | 5.98 | Mixed five-bit |
| Q6_K | 6.73 | Six-bit |
| Q8_0 | 8.41 | Eight-bit |
| BF16 | 15.80 | Conversion reference |

Select **one** Talker independently of the Thinker. Use experimental
`Q4_0_MTP` (2.14 GB), `Q4_0` (2.66 GB),
`Q5_0` (2.83 GB) or `Q8_0` (3.36 GB) for packed weights. To run the original
4.97 GB Talker download `talker/talker.gguf` instead and set `VOICE=original`.
Omitting `--talker-profile` selects the original file for existing snapshots.
Audio input without synthesis requires no Talker download.

Rebuild the native library after updating the code. Set `--device` to
`cpu`, `cuda`, `metal`, `vulkan` or a reported device name such as `Vulkan1`.
This selects both the llama.cpp target and the speech device. llama.cpp
can still run individual unsupported operations on CPU. Use `--gpu-layers`
to limit language offload and `--audio-device` to override the encoder
and Talker together. For example, use `--device metal --audio-device cpu`
to keep speech on CPU. Auto mode leaves language placement to llama.cpp
and prefers CUDA, Metal, then Vulkan for speech. If the selected speech
graph cannot be allocated or an operation is unsupported, auto mode warns
and retries that component on CPU. Explicit device requests report errors. The quantized
text table and linear weights stay packed. Dense speech matrices run in
FP16 with FP32 normalization and recurrent state. Q4_0_MTP additionally
compresses the temporal predictor. Compare pronunciation and duration
on representative utterances before choosing a profile.

## Choose the audio encoder

The native runtime defaults to the original `thinker/audio.gguf` (1,294,632,864
bytes). For smaller devices select `--audio-profile Q8_0` and download
`thinker/audio-Q8_0.gguf` (704,808,928 bytes) instead. Only the selected
audio file is needed to run. The reference Torch and MLX paths still use
the original export. Audio precision is independent of the language and
Talker profiles. The planner never changes precision.

To make Q8 locally from the original, run the following once. This needs
NumPy and the pinned GGUF Python tools, with no HF snapshot or PyTorch.
The command refuses to replace an existing Q8 file.

```bash
python gguf/quantize_audio.py --model-root "$GGUF_ROOT"
python gguf/test_startup.py
```

Q8_0 packs six linear matrices per encoder block across all 32 blocks.
The three convolutions, their output projection, normalization, biases
and multimodal projector retain the source values. The converter checks
tensor names, shapes, finite reconstruction and unchanged tensors.
Quantization can change turn detection, speech and delegated tasks. Keep
the original when precision matters and memory permits.

## Automatic placement and startup check

Rebuild `live` after upgrading the source. The native runner uses GGML's
device memory query on the selected backend. It plans for one accelerator
and the CPU. It uses the selected weight sizes, reserves space for graphs,
runtime allocations, language context and voice history, then fits the
Talker, encoder and last Thinker blocks in that order. The language output
head is the last offload slot. Audio-only input without voice output skips
the Talker reservation. Look for the `placement` JSON on stderr.

- Omit `--gpu-layers` for automatic placement. Pass an integer to disable
  planning and choose the number of language layers manually.
- `--vram-mib 7168` caps the planning budget, including reserves, at 7 GiB
  or the reported free space, whichever is smaller. It cannot be combined
  with `--gpu-layers`. This is an estimate. It cannot enforce a driver
  memory limit or protect against allocations by another process.
- If the device reports no memory information the automatic path uses
  CPU unless you supply a budget or explicit placement. `--audio-device`
  can pin both speech components independently of the language device.
  A manually pinned backend must have enough memory for those components.
- On unified memory systems CPU weights also consume system memory.
  Metal reports a recommended working set. Vulkan memory estimates vary
  by driver. Leave room for the OS and other apps. Reduce the budget or
  select a smaller Talker if allocations fail.

For a compact voice setup, install the Q4_K_M language file, Q8_0 encoder,
Q4_0_MTP Talker and tokenizer assets. Start with the detected free memory.

```bash
python gguf/run.py --model-root "$GGUF_ROOT" --profile Q4_K_M \
    --audio-profile Q8_0 --talker-profile Q4_0_MTP --self-check
python gguf/run.py --model-root "$GGUF_ROOT" --profile Q4_K_M \
    --audio-profile Q8_0 --talker-profile Q4_0_MTP --web
```

The standard GGML Web demo runs this probe before listening. Use
`--no-self-check` to skip it. Offline playback, the Thinker socket,
reference decoding, split prefill and Torch skip the probe. Standalone
`--self-check` prints JSON and exits with 0 when all timed cycles fit
and 2 on a timing overrun. Check the JSON status to distinguish overruns
from invalid CLI arguments. The Web demo warns on timing overruns and
continues to start.

One warmup cycle is reported separately. Each of five timed cycles runs
400 ms of synthetic input through log-mel, Left8, mixed prefill and AR
with a forced response state, five text tokens and a delimiter. It then
synthesizes five consecutive 80 ms audio packets from a fixed independent
text. The combined time measures serial work. The maximum must fit in
400 ms. Probe caches are isolated from the caller. The reusable voice
header stays warm. This short check excludes model loading, system prompt
prefill, Web transport, physical playback and external tools. Validate
real utterances, sustained speech and interruption on the target device.

## Check a new device

Once the weights are available, substitute the desired device and installed
Talker profile below. The test loads one component at a time, compares ten
audio windows and a reset, then compares a Talker step, predicted codec IDs
and an eight-frame waveform with fixed codec history. A high cosine score
does not imply identical free generation. Check a recorded request as well. Add `--audio-profile Q8_0` to both commands for the compact encoder.

```bash
python gguf/check_backend.py --model-root "$GGUF_ROOT" --device vulkan --talker-profile "$VOICE"
python gguf/run.py --model-root "$GGUF_ROOT" --device vulkan --talker-profile "$VOICE" --web
```

## Profile AR decoding

```bash
python gguf/profile_decode.py --model-root "$GGUF_ROOT" --profile "$PROFILE" \
    --device auto --prefix 256 --warmup 16 --steps 64 --trace both
```

The first pass measures uninstrumented one-token decoding with fixed input
IDs. It excludes prefill, audio, network and speech. Use `--trace none` for
throughput and vary `--prefix` to examine context scaling. Compare prediction
arrays from identical runs. Synthetic IDs exercise reproducible inputs but
do not reproduce the distribution of real voice conversations.

The optional `layers` and `ops` passes synchronize at named layer boundaries
or individual operations. Each pair gives calls and cumulative microseconds
per token, averaged over measured steps. KDA and MLA include projections
and normalization. MoE includes routing and shared experts. Instrumentation
changes fusion and scheduling and adds synchronization overhead. Never sum
these figures to estimate ordinary latency. The `matched` field compares
each instrumented pass with the ordinary pass on the same backend.

## Mixed prefill

Rebuild `liblive` when updating from a previous release. The bridge uses
one upstream extended batch for the user header, five audio embeddings
and assistant header. The session still commits every generated token,
including the chunk delimiter. Add `--split-prefill` to `run.py` for the
three-call reference path. The default asks llama.cpp to mask the padding
and mask token and return a greedy token ID. Unsupported backends fall
back to host selection. Use `--reference-decode` for full logits and NumPy
argmax. Both paths feed the end marker separately to preserve the next
prefill batch shape.

To measure the bridge separately, set `AUDIO` to a short recording.
The profiler encodes each recording once and replays the same vectors
and teacher-forced text history. It warms both paths and alternates order.
Times include the logits copy and exclude audio encoding and token decoding.

```bash
python gguf/profile_prefill.py --model-root "$GGUF_ROOT" --profile "$PROFILE" \
    --repeat 4 "$AUDIO"
```

## Run offline

```bash
export HF_HUB_OFFLINE=1
export AUDIO=/path/to/question.wav
python gguf/run.py --model-root "$GGUF_ROOT" --profile "$PROFILE" --talker-profile "$VOICE" --web
```

Wait for the printed address and open [the call page](http://127.0.0.1:18884/).
Test a short question and interrupt during playback. A preview of an external
task exercises the delegation parser without contacting an agent. The demo
binds to loopback. The Web client selects the system prompt per session.

For CPU execution append `--audio-device cpu --gpu-layers 0 --threads 12`.
The thread count is an example. CPU synthesis may lag real time. The bridge
keeps standard weight buffers so batched MLA projections remain valid
when some or all layers run on CPU.

Replay a WAV as JSON events, render the first reply to a new WAV, or run
the Thinker-only loopback WebSocket in separate processes.

```bash
python gguf/run.py --model-root "$GGUF_ROOT" --profile "$PROFILE" --audio "$AUDIO" --tail 24
python gguf/run.py --model-root "$GGUF_ROOT" --profile "$PROFILE" --talker-profile "$VOICE" --audio "$AUDIO" --output reply.wav
python gguf/run.py --model-root "$GGUF_ROOT" --profile "$PROFILE" --socket --port 18885
```

Replay accepts `--system-prompt FILE` or `--prompt-preset para`. The default
comes from the checkpoint. Each call has a separate context. The runtime
feeds 6,400 samples per 400 ms at 16 kHz, carries eight CNN history chunks,
and inserts five projected embeddings before decoding. The prompt, state
tokens and final end marker all advance the cache. The Web demo returns
80 ms packets at 24 kHz with a 400 ms playback lead. The standalone language
file cannot perform the speech pipeline in a generic GGUF chat client.

The default `--context 8192` counts language tokens including audio and
protocol positions. Start a new call before this fills. The independent
`--voice-context 256` sets the sliding Talker KV window in frames, including
the voice header. Repeated headers reuse a cached prefix. Long utterances
split lazily at punctuation, with a hard text limit for unpunctuated input.
Each segment runs to its own speech EOS and restarts with the voice header.
The limits count three units per non-ASCII character and one per ASCII
character, preferring sentence breaks from 84 units, clause breaks from
120 and a hard cut at 168. There is no initial sentence buffering.
The sliding history and text normalization differ from the Torch reference.
A request that exhausts the 2,048-frame safety limit raises an error.

To check the WebSocket path, leave the demo running and use a second
shell with the same environment. Supply speech that elicits a spoken
answer, a reply longer than three audio packets, and an external lookup,
respectively. The test acknowledges playback at 80 ms intervals. It tests
manual cancellation and task preview without accessing a microphone.
The same client can target the HF or SGLang Web server with `--port PORT`.
It reads completed instructions from `chunk.delegations`, checks the spoken
text for leaks and waits for synthesis to finish in the preview test.
It does not execute external tasks.

```bash
python gguf/check_web.py question.wav
python gguf/check_web.py arithmetic.wav --interrupt
python gguf/check_web.py weather.wav --delegation
```

### Timing the streaming Talker

```bash
python gguf/profile_talker.py --model-root "$GGUF_ROOT" --talker-profile "$VOICE" \
    "Hello, how can I help you today?"
```

This times one warmed utterance. The first packet and total real-time
factor use wall time. Steady P50/P95 values exclude the first packet.
GGML stage timings include synchronous backend transfers. The optional
Torch comparison uses CUDA events on GPU. The target is 80 ms per packet
and a real-time factor below one. Percentiles of individual stages do not
add up to the packet percentile.

## Optional reference and conversion environment

Install these for the old `--engine torch` path, HF conversion, calibration
and Torch comparisons. The native Q8 encoder converter and audio comparison
work in the lightweight environment. Use a compatible PyTorch build for your device.
The packed reference Talker on CUDA also requires Triton.

```bash
python -m pip install torch==2.13.0
python -m pip install -r hf/requirements-tts.txt accelerate==1.10.0 sentencepiece protobuf
python gguf/test_live.py
python gguf/compare_runtime.py --model-root "$GGUF_ROOT" --profile "$PROFILE" \
    --talker-profile "$VOICE" --repeat 3 --text '一加二等于三。' "$AUDIO"
```

Use `--device cpu` for CPU comparisons. Allow memory for both engines.
The tool isolates language decoding by replaying identical embeddings
and synchronizing both paths after the final delimiter. It reports
P50/P95/P99 in ms, with decode measured after the first prediction for
chunks longer than two tokens. Free runs then use each encoder's own
output. Compare states, transcript and delegation arguments separately.
The speech test uses short Chinese text, compares the first code logits
and teacher-forced residual predictions, and decodes identical codec IDs
to compare waveforms. Free sampling can change duration and pronunciation
even when these scores agree. Timing excludes loading and initial warmup.

### Interpreting the comparison

In a single-stream Q4_K_M / Q4_0 check on a shared H20-3e, both AR paths
returned identical token sequences for 307 chunks (814 tokens) across 15
short recordings when given identical audio vectors. With independent
encoders, 288 of 307 states and 273 complete chunks matched. Task details
can change or be invented even when both transcripts agree. Verify the
actual delegation payload before acting on it.

On a five-recording subset (four warmed repeats), audio encoding plus
language generation took 27.04 ms P50 on the Torch reference and 23.78 ms
on GGML. AR alone changed from 18.62 to 18.26 ms P50 and from 34.88 to
35.65 ms P95. In a separate four-run short Chinese speech test, the median
of the per-run real-time factors changed from 0.490 to 0.111. These are
single-stream diagnostics. They exclude network and playback and do not
predict capacity or tail latency on other devices.

## Rebuild from a Transformers snapshot

Use a fresh destination outside both source repositories. For the packaged
layout use Git LFS for `*.gguf` and `*/tokenizer.json`. The commands write
about 72 GB of data before any Git LFS storage. Copy the model card as
part of preparing the repository.

```bash
export MODEL_ROOT=/path/to/LLaDA3.0-Live
export GGUF_ROOT=/path/to/new/LLaDA3.0-Live-GGUF
mkdir -p "$GGUF_ROOT"
BF="$GGUF_ROOT/LLaDA3.0-Live-Thinker-BF16.gguf"
python gguf/convert.py "$MODEL_ROOT/thinker" "$BF"
python gguf/native.py "$BF" --threads 12
python gguf/components.py "$MODEL_ROOT" "$GGUF_ROOT"
python gguf/components.py "$MODEL_ROOT" "$GGUF_ROOT" --talker-only Q8_0 Q5_0 Q4_0
cp gguf/model-card.md "$GGUF_ROOT/README.md"
```

To export a subset, pass `--profiles Q3_K_M Q4_K_S Q6_K` to `native.py`
or list specific profiles after `--talker-only`. The latter option needs only
the original Talker folder. It verifies unquantized tensors and samples
reconstructed rows in every quantized matrix.

The converter checks the tokenizer and preserves 157,215 valid IDs out of
157,248 rows. The runtime also excludes the mask token. The causal export
omits the right-context draft convolutions used by SelfSpec. Quantized
variants keep the output head and token embeddings in Q8_0 and expert
routing weights in F32. For 128-column `attn_k_b` matrices llama.cpp uses
a compatible block size when the K format requires 256 columns. The component exporter
compares every audio and speech tensor against the original. The Live
loaders map the two speech GGUF architectures into the existing graphs.

## Calibrate and mix precisions

The basic export above makes standard baseline files. For a release candidate,
collect per-channel mean squared input activations using the **unquantized**
models. Use separate recordings for calibration, selection and evaluation.
Include speech, silence, interruptions, numbers and delegation. For Talker,
use one utterance per line. Calibration runs locally and needs no transcripts
for the Thinker. Keep recordings and calibration data outside the distribution.

The following commands assume the baseline files exist. They use additional
temporary disk space. Use a new staging directory on the same filesystem.

```bash
export CAL=/path/to/calibration
WORK=$(mktemp -d "$GGUF_ROOT/../live-cal.XXXXXX")
mkdir -p "$WORK/fit" "$WORK/release"
NAME=LLaDA3.0-Live-Thinker
ln -s "$GGUF_ROOT/$NAME-BF16.gguf" "$WORK/fit/$NAME-BF16.gguf"
python gguf/calibrate.py --model-root "$GGUF_ROOT" --output "$WORK/live.npz" "$CAL"/*.wav
python gguf/calibrate.py --model-root "$GGUF_ROOT" --output "$WORK/voice.npz" \
    --talker-text "$CAL/utterances.txt"
python gguf/native.py "$WORK/fit/$NAME-BF16.gguf" --imatrix "$WORK/live.npz" \
    --profiles Q3_K_M Q6_K Q8_0
python gguf/components.py "$MODEL_ROOT" "$WORK/release" --talker-only Q4_0 Q5_0 Q8_0 \
    --imatrix "$WORK/voice.npz"
base="$GGUF_ROOT/$NAME"
fit="$WORK/fit/$NAME"
dst="$WORK/release/$NAME"
for p in Q4_K_S Q5_K_S; do
    python gguf/mix.py "$base-$p.gguf" "$base-Q8_0.gguf" "$dst-$p.gguf"
done
python gguf/mix.py "$base-Q4_K_M.gguf" "$fit-Q8_0.gguf" "$dst-Q4_K_M.gguf"
python gguf/mix.py "$fit-Q3_K_M.gguf" "$fit-Q8_0.gguf" "$dst-Q3_K_M.gguf" \
    --down "$fit-Q6_K.gguf" --layers 1 2 3 4 20 21 22 23
python gguf/mix.py "$base-Q5_K_M.gguf" "$fit-Q8_0.gguf" "$dst-Q5_K_M.gguf" \
    --down "$fit-Q6_K.gguf" --layers 1 2 3 4 20 21 22 23
python gguf/mix.py "$fit-Q6_K.gguf" "$base-Q8_0.gguf" "$dst-Q6_K.gguf"
cp -R "$GGUF_ROOT/thinker" "$WORK/release/"
cp "$base-Q8_0.gguf" "$base-BF16.gguf" "$WORK/release/"
cp "$GGUF_ROOT/talker/talker.gguf" "$WORK/release/talker/"
```

Only mix exports of the **same checkpoint**. Names and shapes cannot establish
weight provenance. The first argument supplies expert weights and metadata,
the second supplies shared and attention matrices. The optional donor protects
expert down projections near the input and output. File names identify the
base profile, not a uniform bit width. F32 routing weights remain unchanged.

The collector groups inputs by actual expert route and shrinks low-traffic
experts toward the layer average. The NPZ files contain Live statistics,
not llama.cpp binary imatrix files. llama.cpp handles K-quant packing. For
Q8_0 and the Talker projections, the exporter compares several block scales
and minimizes channel-weighted squared error, keeping the standard encoding
as a candidate. No calibration callback runs during ordinary inference.

Compare both roots before distributing a candidate. Weighting every matrix
can hurt, especially at intermediate bit widths. Keep the baseline when it
wins. Check turn timing, correct arguments, repeated actions and complete
speech in addition to token metrics. The commands describe a recipe, not
byte-exact reproduction across different calibration sets and hardware.


### Screening results

The following small regression used an H20, 18 synthetic calibration
utterances and eight development prompts. Ten additional synthetic
questions in Chinese and English provided 582 teacher-forced positions,
including 218 first tokens. The figures compare the baseline and the
selected exports with the same HF history. We also examined free
generations and tried alternative blends after observing errors on this
set. Treat these numbers as diagnostics, not a general quality benchmark.

| Thinker | Baseline KL | Selected KL | Baseline top-1 matches | Selected top-1 matches |
| --- | ---: | ---: | ---: | ---: |
| Q3_K_M | 0.100053 | 0.044684 | 529 | 554 |
| Q4_K_S | 0.053558 | 0.026182 | 551 | 566 |
| Q4_K_M | 0.050059 | 0.022872 | 557 | 565 |
| Q5_K_S | 0.015853 | 0.009476 | 561 | 570 |
| Q5_K_M | 0.015598 | 0.008794 | 563 | 569 |
| Q6_K | 0.011102 | 0.007269 | 564 | 571 |
| Q8_0 | 0.005317 | 0.005317 | 571 | 571 |

Every selected profile matched 218 first tokens. Free generation still
produced errors including invented meeting details or a departure date
that the speaker had never specified. Ask for confirmation before acting
on a generated task. Q4_K_S also had one protocol error in 206 development
chunks. Q4_K_M is the default compact Thinker.

For Talker, replaying 469 calls with the same unquantized inputs and KV
on nine texts reduced the first-code mean KL from 0.02272 to 0.01663
(Q4_0), 0.00509 to 0.00410 (Q5_0) and 0.000086 to 0.000062 (Q8_0).
Q5_0 lost two top-1 matches despite lower KL. All 27 free syntheses reached
EOS without forced chunk advancement. These tests do not measure perceived
speech quality or guarantee intelligibility of URLs and long numbers.

## Compare audio precision

Install both encoder files for this comparison. It keeps both encoders
resident and shares one language model. On small GPUs explicitly limit
`--gpu-layers` to leave room for both encoders. Without a limit this
diagnostic requests full language offload.

```bash
python gguf/compare_audio.py --model-root "$GGUF_ROOT" --device cuda \
    --profile Q4_K_M --repeat 2 --tail 12 question.wav weather.wav
```

Each recording starts with a fresh history for each profile. The first
pair measures embedding cosine, free-running state, token, text and task
agreement. Timed repeats alternate order and synchronize the final token.
The time arrays contain the original and Q8_0 profiles in order, each
with encoder and encoder-plus-language P50/P95/P99 in milliseconds.
Use `--show-text` only when it is appropriate to log reply and task text.
Check the underlying requests for semantic correctness. Empty task lists
count as matches too. Replay both configurations with `check_web.py` to
include Talker and transport. The `source_to_first_ms` field starts when
the client sends the chunk that triggered speech. The `cancel_ms` field
measures manual interrupt to cancellation event on the local socket.

### Example measurements

One shared H20-3e, CUDA, Q4_K_M, AR greedy, 8,192 context, six CPU
threads. These are diagnostics on a shared server. A budget simulates
placement only. It cannot predict latency on an 8 GiB consumer GPU.

A full-offload comparison used 41 short synthesized Chinese and English
requests with 12 trailing silent chunks each. Among 747 chunks the two
profiles agreed on 715 states and 668 entire token sequences, with zero
parser errors on either path. All clips produced text. Across clips 26
transcripts and 36 task lists matched exactly. Each path produced tasks
on nine clips, with eight overlapping. Mean embedding cosine was 0.99926
and the minimum was 0.87463. An enumeration of digits became an unexpected
order lookup on Q8. That lookup disappeared on replay with partial GPU
offload. Changing device placement can also change model outputs. Both
profiles sometimes produced incorrect dates or unrelated actions. These counts measure agreement, not accuracy. Do not
authorize an external action based on the probe or a matching state.

| Encoder | Audio P50 / P95 (ms) | Audio + language P50 / P95 (ms) |
| --- | ---: | ---: |
| Original | 9.50 / 17.31 | 43.43 / 73.59 |
| Q8_0 | 10.13 / 18.48 | 44.82 / 76.12 |

A separate WebSocket replay used the Q4_0_MTP Talker and a 400 ms
playback lead. Each row covers one arithmetic request, a manual
cancellation after packet three and a weather delegation preview. All
twelve calls returned finite audio. The table reports sampled process
memory, the median source-to-first-packet time across three calls and
the worst input step including queuing. The placement column includes
the output head as slot 25. Other workloads varied between runs.

| Planner budget | Encoder | GPU slots | MiB | First packet (ms) | Worst step (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 8192 MiB | Original | 17 | 7134 | 146.3 | 147.9 |
| 8192 MiB | Q8_0 | 20 | 7138 | 100.7 | 102.3 |
| Available memory | Original | 25 | 8518 | 164.6 | 90.9 |
| Available memory | Q8_0 | 25 | 7954 | 182.1 | 77.3 |

Q8 freed about 564 MiB at equal placement. The capped planner spent
that space on three more language blocks. Using Q8 solely for encoder
speed is unlikely to help on this configuration. Repeat the startup
check under representative load and allow for first-use overhead.
At the 8192 MiB budget the serial probe measured 164.18 ms (original)
and 127.24 ms (Q8) median per cycle during the first test. A later Q8
run under contention measured 331.21 ms at the same budget. A separate
256-context stress run exceeded 400 ms in all five cycles.

## Compare a recording

On a GPU with enough memory for the HF reference, replay a short question.
Use `--profiles Q4_K_M` to compare only one available file.

```bash
python gguf/compare.py --hf "$MODEL_ROOT" --model-root "$GGUF_ROOT" \
    --audio "$AUDIO" --profiles BF16 Q8_0 Q5_K_M Q4_K_M
```

The comparison uses identical audio embeddings and forces the HF token
history at each position. It reports matching first tokens per chunk,
top-1 agreement, mean cosine similarity and mean KL divergence from HF
to the candidate (nats per token). Check free
generation separately with the replay commands. A close logit match can
still lead to different wording, dates, task arguments or turn decisions.
For performance comparisons, time prompt prefill separately from
`step_ms`. That metric covers audio encoding and language generation,
excluding speech synthesis, playback, network and any external tools.

## Optional mixed-precision temporal predictor

Start from a GGUF directory containing the original Talker and the fitted
`talker/talker-Q4_0.gguf`. Provide representative UTF-8 utterances, one per
line, with a mixture of languages, lengths and speaking styles.

```bash
python gguf/calibrate.py --model-root "$GGUF_ROOT" --talker-text utterances.txt \
    --mtp --output mtp.npz
python gguf/mtp.py --model-root "$GGUF_ROOT" --imatrix mtp.npz --q8-share 0.38
python gguf/profile_talker.py --model-root "$GGUF_ROOT" --talker-profile Q4_0_MTP \
    "Here is an example sentence for speech timing."
```

The calibration pass collects per-input second moments for 131 temporal
projections. The converter ranks sampled relative Q4 reconstruction error
weighted by these moments and assigns Q8 under a parameter budget. It
refits the block scales, uses uniform weights for wholly inactive inputs,
and verifies the remaining tensors are unchanged. The output goes to
`talker/talker-Q4_0_MTP.gguf`. Use `--out-dir` to test a different budget
without replacing the published file. Compare latency, pronunciation and
completion on held-out speech before choosing the smaller profile.
