# LLaDA-Live

Run a full-duplex voice assistant with SGLang and SGLang-Omni. The Thinker listens every 400 ms, including while the Talker is speaking. A caller can interrupt a reply and continue the conversation without starting a new session.

The default deployment uses streaming AR greedy decoding on GPU 0 and one SGLang MTP Talker with eight synthesis slots on GPU 1. The Web gateway limits unacknowledged playback to 400 ms. Audio recording and external task execution are off. The UI can preview tasks without a provider.

| Goal | Start here |
| --- | --- |
| Deploy from model weights | [Prepare the host and models](#prepare-the-host-and-models) |
| Install on a disconnected GPU host | [Offline installation](#offline-installation) |
| Test simultaneous calls and interruptions | [Verify eight calls](#verify-eight-calls) |
| Use speculative decoding or in-process AR | [Choose a Thinker](#choose-a-thinker) |
| Run speech synthesis separately | [Run the Talker on its own](#run-the-talker-on-its-own) |
| Integrate a client or backend | [Conversation protocol](#conversation-protocol) and [Background tasks](#background-tasks) |
| Tune or restart a deployment | [Operations](#operations) |

## Prepare the host and models

Keep the shared `web/` directory beside `sglang/`. The launcher serves its static assets and needs no frontend build. Run the following Bash commands from the directory containing `config/` and `scripts/` (`cd sglang` in the combined checkout) in the same shell unless specified otherwise.

The tested host ran Ubuntu 24.04 on x86-64, CPython 3.12 with venv and pip, two NVIDIA H20-3e GPUs, a compatible driver and the CUDA 13 toolkit. Install Git, GCC, G++ and curl. Node.js enables the browser worklet and playback tests. Allow at least 100 GiB of executable working space in addition to the model weights. Check `nvidia-smi`, `nvcc --version` and `python3 -V` before continuing. Configure CUDA forward compatibility libraries if required by the host driver.

### Thinker weights

Download a reviewed [model snapshot](https://huggingface.co/inclusionAI/LLaDA3.0-Live) outside the source tree. On a connected machine with the Hugging Face CLI installed, replace REVISION with an immutable commit hash. For offline use, transfer the entire snapshot. Skip the download if the local copy is already present.

```bash
export DUPLEX_MODEL_ROOT=/path/to/LLaDA3.0-Live
hf download inclusionAI/LLaDA3.0-Live --revision REVISION --local-dir "$DUPLEX_MODEL_ROOT"
export DUPLEX_LLADA_LIVE_MODEL="$DUPLEX_MODEL_ROOT/thinker"
python3 third_party/sglang/python/sglang/srt/configs/llada_live_contract.py "$DUPLEX_LLADA_LIVE_MODEL"
```

The snapshot contains one Thinker checkpoint for Transformers, SGLang AR and SelfSpec. Its default prompt comes from `thinker/config.json`. Set `DUPLEX_LLADA_LIVE_SYSTEM_PROMPT` to a file path for an override. The gateway uses the [bundled protocol](../../src/duplex_live/duplex_protocol.py) and [prompt helpers](../../src/duplex_live/system_prompt.py). The runtime reads Thinker weights and configuration without importing Python code from the snapshot. The audio protocol uses 400 ms blocks and up to five speech tokens per block.

The Web UI reads the available presets from the service. The default `delegate` prompt allows a spoken acknowledgement before a task. The optional `para` and `gui` prompts come from `duplex.additional_system_prompts`. Selecting GUI switches the Web UI to preview and disables execution for that preset. A direct GUI delegation may have no spoken text. A file override remains available as the service default. Editing a preset creates a custom prompt for the next call. API clients choose execution policy separately via `delegation_mode`.

### Talker weights

Use the matching `talker/` directory, including its tokenizer, configuration and single safetensors file. The SGLang and PyTorch runtimes read the Talker, temporal MTP, feedback and waveform decoder from this file. The serving runtime routes tokens using the `router/` tables in the same snapshot.

## Install the serving stack

Start from a fresh checkout and exit any activated Conda or Python environment. Use a dedicated home and cache for this shell. Keep the working directory at the example root when sourcing the configuration.

```bash
umask 077
mkdir -p runtime/{home,cache,tmp}
export HOME="$PWD/runtime/home" TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null OMP_NUM_THREADS=1
```

Choose **one** installation method. Both use [public SGLang at 17ba2c2](https://github.com/sgl-project/sglang/commit/17ba2c2e7c7b81f31a8a9e693e7435ab262c16b4). The preparation script verifies the source tree and license, applies the patches in `scripts/patches` and adds the modules in `third_party/sglang`. The resulting engine source is in `runtime/sglang-selfspec`.

### Online installation

Use this path when the host can reach GitHub, PyPI and the NVIDIA Python package index.

```bash
python3 scripts/prepare_sglang.py
bash scripts/setup_clean.sh
```

Continue at [Check the installation](#check-the-installation).

### Offline installation

On a connected Linux x86-64 machine with CPython 3.12, run the following from the same release checkout.

```bash
rev=17ba2c2e7c7b81f31a8a9e693e7435ab262c16b4
git init -q upstream
git -C upstream fetch --depth=1 --no-tags https://github.com/sgl-project/sglang.git "$rev"
git -C upstream archive --format=tar.gz "$rev" python/sglang LICENSE > sglang.tar.gz
python3 -m venv downloader
mkdir -p wheels
for profile in native engine mtp-sglang; do
  downloader/bin/python -m pip download --no-deps --require-hashes --only-binary=:all: \
    --index-url https://pypi.org/simple --extra-index-url https://pypi.nvidia.com \
    -r "requirements/cu13/$profile.txt" -d wheels
done
```

Copy `sglang.tar.gz` and the complete `wheels/` directory to the GPU host. Back in the SGLang directory on that host, substitute the absolute paths below. This is the installation method used for the eight-call reference run.

```bash
export SGLANG_TEST_ARCHIVE=/path/to/sglang.tar.gz
python3 scripts/prepare_sglang.py --archive "$SGLANG_TEST_ARCHIVE"
bash scripts/setup_clean.sh --wheelhouse /path/to/wheels
```

### Check the installation

The default installer creates two virtual environments without system site packages. It refuses to overwrite an existing environment. The directory name `selfspec` is shared by both streaming decoding modes.

| Directory | Responsibility | Tested packages |
| --- | --- | --- |
| `runtime/sglang` | Web, audio, SGLang Talker, session control and tests | SGLang-Omni 0.2.0, SGLang 0.5.22, Torch 2.14.1 |
| `runtime/selfspec` | Patched upstream engine | Torch 2.13.0 |

The Linux CPython 3.12 profile pins the packages for this voice path by SHA-256 in `requirements/cu13/`. It uses `--no-deps` with explicit package lists. The Thinker engine passed `pip check`. In the front-end environment, the full SGLang and Omni distributions declare additional dependencies and conflicting constraints on cuda-tile, nvidia-cutlass-dsl, tokenizers, xgrammar and qwen-vl-utils. Use separate environments for other workloads.

```bash
export HF_HUB_OFFLINE=1
python3 scripts/prepare_sglang.py --check
bash scripts/test.sh
cp -n config/local.env.example config/local.env
```

The source check verifies the patched tree. The test runner checks protocol handling, session isolation, playback and other CPU fixtures. It skips the browser tests if Node.js is missing.

## Configure the service

When upgrading an existing checkout, keep a copy of your local settings and use the current `config/local.env.example` as the template. Transfer your model paths, GPU assignments, ports and other overrides to the corresponding `DUPLEX_LLADA_LIVE_*` settings. Rebuild the patched SGLang source in a fresh directory with `scripts/prepare_sglang.py` and set `DUPLEX_CLOVER_SOURCE` to that directory. Start the gateway, session service and speech workers from the same revision. The token transport identifier is `llada_live_ids`.

Edit the `DUPLEX_MODEL_ROOT` assignment near the top of `config/local.env` before the derived paths. Set it to the absolute directory containing `thinker/`, `talker/` and `router/`. Keep `DUPLEX_TALKER_PYTHON` at `$PWD/runtime/sglang/bin/python` for the default worker. The default voice is `llada_female`.

The template selects `DUPLEX_LLADA_LIVE_ENGINE=sglang`, `DUPLEX_CLOVER_MODE=ar` and `DUPLEX_CLOVER_SAMPLING=greedy`. Keep these defaults for the first run. The `CLOVER` prefix is a historical launcher name. The default AR path runs the backbone directly. For other configurations, see [Choose a Thinker](#choose-a-thinker).

The default SGLang Talker loads the single HF checkpoint directly. Continue to [Start a call](#start-a-call). See [SGLang synthesis](#sglang-synthesis) for speech-only validation.

## Start a call

```bash
source config/local.env
bash scripts/start_llada_live.sh
export DUPLEX_NATIVE_URL="http://127.0.0.1:${DUPLEX_LLADA_LIVE_PORT:-18892}"
curl -fsS --retry 10 --retry-connrefused "${DUPLEX_UI_PUBLIC_BASE}api/status"
curl -fsS "$DUPLEX_NATIVE_URL/health" | python3 -c '
import json, sys
h = json.load(sys.stdin)
assert h["ready"] and h["speculative_algorithm"] is None
assert h["inference_policy"] == "greedy" and h["max_sessions"] == 8
assert h["tts"]["synthesis_slots"] == 8
print(h["tts"]["backend"], h["kv_pool_tokens"])'
```

Expect `mtp-llada-live-sglang` for the default profile and a pool of 262,144 tokens. Open [the local call page](http://127.0.0.1:18884/) in a browser on the server host. Start a call, ask for a story and interrupt the reply. The [shared Web demo](../../../web/index.html) follows the browser language. Select English or Chinese to override it without changing the model prompt or interrupting the call. The page always sends 400 ms frames. Choose a system prompt preset before starting. **Custom** opens the prompt editor. Expand **Delegation** to select a configured worker or preview a task. Echo tests, noise thresholds and diagnostics are also available in collapsed sections. Microphone access requires a secure context such as loopback or HTTPS.

The launcher warms up the Thinker and Talker before starting the front end and gateway. Cold starts include Triton compilation and CUDA Graph capture. The front end probes nine audio history sizes with a disposable session, then releases its state. Check `logs/engine.log`, `logs/llada_live_speech_worker0.log`, `logs/llada_live_service.log` and `logs/web_ui.log` if startup stalls.

To enable file replay or the speaker echo test, set `DUPLEX_SAMPLE_AUDIO` to an approved WAV path before launch. Anyone with access to the service can read that file at `/api/sample`. Review [Operations](#operations) before sharing the UI.

## Verify eight calls

Use an idle test instance. The following optional step produces the three spoken requests from the HF Talker using PyTorch. The Chinese test phrases request a rabbit story, interrupt it with “What is three plus five?”, and ask for a count from one to one hundred. Keeping the original audio prompts makes repeat runs easier to compare. You can also supply your own WAV files under the same names.

```bash
source config/local.env
mkdir -p results
synth() {
  CUDA_VISIBLE_DEVICES=1 "$DUPLEX_TALKER_PYTHON" scripts/infer_mtp.py \
    --backend torch --device cuda --model "$DUPLEX_MTP_MODEL" \
    --language zh --text "$2" --out "results/$1.wav"
}
synth story "你好，给我讲一个小兔子去森林里探险的故事吧，讲得详细一点。"
synth interrupt "停一下，先别讲了。请告诉我，三加五等于几？"
synth count "请你从一数到一百，每个数字都说出来，不要停，也不要省略任何数字。"
```

The client synchronizes eight WebSocket connections, sends a 400 ms input every 400 ms and acknowledges received PCM on a simulated playback clock. Each interruption occurs at chunk 18, 7.2 seconds into the call. Adjust `--at` for other recordings so that all callers are hearing speech when they interrupt.

```bash
run_calls() {
  runtime/sglang/bin/python benchmarks/verify_calls.py "results/$1.wav" \
    --url "$DUPLEX_UI_PUBLIC_BASE" --calls 8 --text --out "results/$2.json" "${@:3}"
}
run_calls story voice --chunks 52 --at 18 --follow results/interrupt.wav
run_calls story manual --chunks 52 --at 18 --follow results/interrupt.wav --manual
run_calls count sustained --chunks 270 --require-drain --min-overlap 50
```

Check the exit status of **each** command. Reports are in `results/{voice,manual,sustained}.json`. A passing run has zero `misses`, `errors`, `gaps`, `stale` and `restarts`. For both interruptions, `active`, `interrupted` and `recovered` must each be 8. For sustained playback, all eight streams must drain and play together continuously for more than 50 seconds.

### Read the results

Timing arrays report P50, P99 and maximum in milliseconds. `ready` measures session setup. `opening` uses the first two input blocks per session. `rtt` covers input submission through the corresponding Thinker decision. `first` starts at the speech-start event and ends at the first PCM packet. `cancel_ms` starts when the client submits the interruption. Microphone capture and input chunking add time in a real call.

The following measurements used the shared single-file Thinker in a two-H20-3e AR greedy run with 400 ms playback lead and the default eight-slot worker. Repeat these checks when changing checkpoints.

| Scenario | Chunks | First two max | RTT P50 / P99 / max | First PCM P99 | Cancel P50 / P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Voice interruption | 416 | 83.63 | 61.18 / 167.58 / 172.88 | 49.50 | 65.49 / 87.31 |
| Manual interruption | 416 | 80.13 | 61.88 / 165.45 / 167.16 | 55.16 | 8.87 / 15.44 |
| Sustained speech | 2,160 | 84.59 | 74.33 / 173.71 / 187.56 | 55.38 | — |

All 2,992 chunks met the 400 ms deadline. All eight streams played together for 75.37 seconds and drained. All 16 interrupted calls resumed and answered the arithmetic question correctly. These local measurements exclude physical audio devices, acoustic echo, external providers and wide-area networking.

**Check content separately.** Inspect `calls[].text` and listen to a sample. All eight transcripts in this run counted from 1 through 100 in order. The timing checks do not grade response accuracy. If `active` is zero, inspect the playback spans before interpreting cancellation results. In this run the first reply had already ended by 9.2 seconds.

For a shorter four-session check with your own input, run the following against the default local UI. Expect `MULTISESSION_PASS 4`.

```bash
export DUPLEX_WEB_TEST_URL="${DUPLEX_UI_PUBLIC_BASE%/}"
export DUPLEX_SAMPLE_AUDIO=/path/to/question.wav
DUPLEX_WEB_TEST_SESSIONS=4 DUPLEX_WEB_TEST_CHUNKS=36 DUPLEX_WEB_REQUIRE_REALTIME=1 \
  runtime/sglang/bin/python benchmarks/verify_web.py
```

## Choose a Thinker

Set the desired values in `config/local.env` before launching. Restart both the engine and front end after changing the decoding mode. The Web and Talker protocols stay the same.

| Streaming mode | `DUPLEX_CLOVER_MODE` | `DUPLEX_CLOVER_SAMPLING` | Expected `speculative_algorithm` |
| --- | --- | --- | --- |
| AR greedy (default) | `ar` | `greedy` | `null` |
| SelfSpec greedy | `self-spec` | `greedy` | `CLOVER` |
| SelfSpec rejection | `self-spec` | `rejection` | `CLOVER` |

### SelfSpec rejection sampling

Use the same single-file Thinker as AR. Set these overrides at the end of the configuration file, start the service and run the mode-specific checks below in place of the AR assertions.

```bash
export DUPLEX_CLOVER_MODE=self-spec
export DUPLEX_CLOVER_SAMPLING=rejection
export DUPLEX_SPEECH_TEMPERATURE=0.30 DUPLEX_SPEECH_TOP_K=10 DUPLEX_SPEECH_TOP_P=0.90
export DUPLEX_SPEECH_REPETITION_PENALTY=1.05 DUPLEX_SPEECH_HISTORY=128
```

The single-GPU Thinker uses the streaming CLOVER worker with token-aligned rejection and residual sampling. The reference profile uses proposal and verification widths of eight. Set a positive temperature, top-k from 2 to 64 and a verification width of at least two. Prefill chooses the first state greedily. Rejection sampling applies to speech, while control tokens and delegated text remain deterministic. Only the target distribution receives the repetition penalty. Each row commits its accepted prefix up to the chunk boundary or length limit. Probability calculations run outside the draft and verification CUDA graphs.

```bash
source config/local.env
export DUPLEX_NATIVE_URL="http://127.0.0.1:${DUPLEX_LLADA_LIVE_PORT:-18892}"
runtime/sglang/bin/python - <<'PYTHON'
import json, os, urllib.request

def read(name, route):
    with urllib.request.urlopen(os.environ[name] + route, timeout=5) as r:
        return json.load(r)

engine = read("DUPLEX_CLOVER_URL", "/server_info")
health = read("DUPLEX_NATIVE_URL", "/health")
assert engine["speculative_algorithm"] == "CLOVER"
assert engine["duplex_rejection"] and health["inference_policy"] == "rejection"
assert health["ready"]
print(health["speech_decoding"])
PYTHON
runtime/sglang/bin/python tests/test_clover_sampling.py
```

A separate two-H20-3e SelfSpec run used the same eight-slot layout and a static memory fraction of 0.40. The following results show how playback lead affected that run. Sampled responses vary between runs.

| Lead | Scenario | Chunks | RTT P50 / P99 / max (ms) | Cancel P50 / P99 (ms) | Longest overlap (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 400 ms | Sustained | 2,160 | 99.2 / 180.6 / 209.2 | — | 68.12 |
| 800 ms | Sustained | 2,160 | 99.0 / 179.9 / 228.3 | — | 73.87 |
| 400 ms | Voice | 416 | 85.0 / 256.9 / 277.7 | 484.3 / 518.5 | 2.73 |
| 800 ms | Voice | 416 | 86.5 / 247.7 / 269.0 | 485.7 / 519.0 | 2.73 |
| 400 ms | Manual | 416 | 86.9 / 248.9 / 271.4 | 6.3 / 11.0 | 2.31 |
| 800 ms | Manual | 416 | 86.4 / 255.0 / 257.6 | 6.2 / 11.3 | 2.33 |

All 5,984 chunks met their deadlines. Both sustained tests drained, and all interrupted sessions recovered. A voice interruption may need a second input block for detection. The playback lead does not bound that detection time.

### Compare greedy modes

Start a SelfSpec greedy instance first. With enough free GPU memory, launch the AR control on another port from a second terminal in the repository root. Keep the same weights, prompt, audio, batch size and short-prefill settings.

```bash
DUPLEX_CLOVER_PORT=18897 DUPLEX_CLOVER_MODE=ar bash scripts/start_selfspec_engine.sh
```

Once both engines are ready, compare token output, committed KV length and audio history. Inspect any protocol warnings in the report.

```bash
source config/local.env
export DUPLEX_SAMPLE_AUDIO=/path/to/question.wav
runtime/sglang/bin/python benchmarks/verify_selfspec_sglang.py \
  --model "$DUPLEX_LLADA_LIVE_MODEL" --audio "$DUPLEX_SAMPLE_AUDIO" --stream-only \
  --ar-url http://127.0.0.1:18897 --clover-url "$DUPLEX_CLOVER_URL" \
  --lanes 4 --chunks 80 --output results/greedy-check.json
```

### In-process Omni AR

The optional in-process adapter uses `DUPLEX_LLADA_LIVE_ENGINE=omni` and the same Thinker directory. The launcher prepares a text-only configuration under `DUPLEX_LLADA_LIVE_NATIVE_MODEL` and links to the original weights. Use a fresh destination and keep the source directory available. This path skips the standalone engine.

## Run the Talker on its own

The standalone synthesizer needs the HF Talker directory. It emits 1,920 samples per frame at 24 kHz, or 80 ms of audio. It checks frame lengths, finite samples and end-of-stream. The reported real-time factor is synthesis time divided by audio duration after initialization. Values below one indicate faster-than-real-time synthesis.

### SGLang synthesis

The default speech worker uses SGLang 0.5.22 SRT kernels for the Talker and temporal MTP blocks. These include BF16 RMSNorm, fused SiLU multiplication and Triton decode attention. The application schedules the four stages directly. It owns the bounded per-session KV window and waveform state, and does not launch a second language server. Text projection, prefix processing and waveform generation use PyTorch. It loads the Talker weights directly in the SGLang environment.

For a standalone check, select one idle GPU and run the following commands with the Talker directory. Use separate processes for these checks and the live service.

```bash
source config/local.env
export CUDA_VISIBLE_DEVICES=1
py=runtime/sglang/bin/python
"$py" scripts/infer_mtp.py --backend sglang --device cuda \
  --model "$DUPLEX_MTP_MODEL" --language en --text 'Hello, how are you today?' --out /tmp/sglang.wav
"$py" benchmarks/verify_mtp_sglang.py
"$py" benchmarks/benchmark_mtp.py --backend sglang --model "$DUPLEX_MTP_MODEL" \
  --streams 1 4 8 --wait-ms 3 --output results/sglang-mtp
```

The verifier checks mixed-length masks against SDPA, routes real Thinker IDs, cancels every slot after twelve audio frames, checks queue cleanup, then reuses the slots through natural EOS. The benchmark uses a complete Mandarin passage with 127 Chinese characters, fixed seed, warmed speaker prefix and a 3 ms batch window. It writes audio and JSON reports.

To measure long utterances, repeat the passage within one session per stream. This exercises KV compaction without resetting the cache between repetitions.

```bash
"$py" benchmarks/benchmark_mtp.py --backend sglang --model "$DUPLEX_MTP_MODEL" \
  --streams 8 --wait-ms 3 --repeat-text 2 --output results/sglang-long
```

The SGLang worker and benchmark collect and freeze long-lived Python objects after graph warmup. New session objects remain eligible for collection. Each session gathers its own rolling KV window across layers and rotates only the retained keys. This keeps one session's compaction from modifying another session's cache.

Inspect `report.json` for the slowest stream's real-time factor (RTF), frame intervals and `required_lead_ms`. Each frame represents 80 ms of audio. The lead estimate accumulates delays above 80 ms and resets unused surplus after each recovery. An RTF below one measures throughput. Check the lead estimate and `late` as well to catch bursts of slow frames. These metrics exclude the Thinker, network and physical playback.

In one H20-3e run of the eight-stream command above, each stream reached EOS after 685 frames (54.8 seconds). The slowest RTF was 0.577. The median, P99 and maximum frame intervals were 44.5, 71.1 and 115.0 ms. The largest cumulative deficit was 35.0 ms. Repeat the test on the deployment hardware before lowering the playback limit.

### PyTorch on CPU or CUDA

With the clean installation, set `py=runtime/sglang/bin/python` and skip the first three commands. For a separate installation, create a virtual environment and install the PyTorch build for the target device. The CPU example uses the default PyPI build. This path only needs the PyTorch speech dependencies.

```bash
python3 -m venv runtime/talker-torch
py=runtime/talker-torch/bin/python
"$py" -m pip install torch -r requirements/mtp-torch.txt
"$py" tests/test_mtp_graphs.py
"$py" scripts/infer_mtp.py --backend torch --model /path/to/LLaDA3.0-Live/talker \
  --device cpu --threads 6 --language en --text 'Hello, how are you today?' --out /tmp/torch.wav
```

Use `--device cuda` for a CUDA build. The CLI accepts `--speaker`, `--instruct`, `--seed` and `--no-tn` for already normalized text. Allow about 10 GiB for FP32 weights, plus cache and working memory. The eager runtime uses FP32 operations and rounds waveform decoder weights through BF16 on load. CPU and CUDA have been exercised. Other devices need compatible SDPA, grouped convolution, sampling and random generators.

To connect this backend to the Web service, set the following options in `config/local.env`. Point `DUPLEX_TALKER_PYTHON` at the chosen interpreter. Restart the speech service and front end. The Thinker still requires its GPU runtime.

```bash
export DUPLEX_TTS_BACKEND=mtp DUPLEX_MTP_RUNTIME=torch
export DUPLEX_MTP_MODEL=/path/to/LLaDA3.0-Live/talker
export DUPLEX_MTP_DEVICE=cpu DUPLEX_MTP_THREADS=6
export DUPLEX_TTS_WORKERS=1 DUPLEX_TTS_SLOTS_PER_WORKER=1
```

Each eager worker serves one synthesis stream at a time. For GPU synthesis, use `DUPLEX_MTP_DEVICE=cuda` and select the physical device with `DUPLEX_TTS_GPUS`. Measure the intended workload before using this backend for interactive calls.

The Web runtime also performs incremental tokenization, instruct selection, vocabulary mapping and interruption handling. Use the Web tests to measure these components together.

## Conversation protocol

The browser connects to `/api/conversation` on the web origin. It sends a JSON start message followed by binary audio frames. Omit `backend_model` to use `default_model` from `GET /api/status`, or select a value from `backend_models`. Unknown names are rejected. The browser supplies the Origin header. The HF Web demo implements the same call protocol for one caller. The standalone HF Thinker socket has a separate event format.

```json
{"type":"start","chunk_ms":400,"delegation_mode":"preview"}
```

Wait for `ready`. Each binary message contains 6,400 little-endian float32 samples at 16 kHz, or 25,600 bytes. Send one message every 400 ms, including quiet periods. The gateway forwards a sequence number to the native session. Each session owns its audio history, KV/KDA state, active answer and partial task.

### From input to speech

1. The CNN encodes the current audio. Left8 retains at most eight preceding blocks and emits five current audio embeddings.
2. The Thinker reads the audio and any completed task feedback, then produces state, optional speech and control tokens.
3. `DelegationStream` in `src/duplex_live/duplex_protocol.py` parses the full block. Only `text_token_ids` enter the speech pipeline. Raw IDs remain available for diagnostics and may contain task details.
4. The router maps LLaDA-Live IDs to Qwen text tokens. The Talker streams 24 kHz output. The browser acknowledges playback. Cancellation advances the playback epoch so delayed packets from the previous epoch are discarded. A manual stop during an open response also suppresses the rest of its speech until the model leaves the response, ends the turn or starts a delegation. Input processing continues throughout.

### Task boundaries

A valid task is plain text between `<delegation>` and `</delegation>`. The parser can hold it across blocks. The normal acknowledgement remains speakable. A complete valid task is dispatched once when execution is enabled. Preview exposes the task for inspection without calling a provider.

| Generated blocks | Speech | Dispatch |
| --- | --- | --- |
| `<response>OK<delegation>A<im_end>` then `<response>B</delegation><turn_eos><im_end>` | OK | AB once |
| `<delegation>A<im_end>` then `<response>B</delegation>C<turn_eos><im_end>` | C | None |
| `<response><delegation>A<im_end>` then `<listen><im_end>` | None | None |

These examples abbreviate end markers. The tokenizer and checkpoint protocol define their actual IDs. If the first token is not a valid state, the parser checks offset zero for an opening boundary and records `invalid_first_state`. It suppresses the block's speech and invalidates any open task until its matching close. Nested tags, empty tasks and interrupted tasks cannot trigger execution. The parser does not change model history.

Run `python3 tests/test_duplex_protocol.py` for parser checks. The service tests in `tests/test_delegation.py` and `tests/test_delegation_playback.py` cover speech and task boundaries.

## Background tasks

The protocol parser always separates tasks from speech, even when a tag spans chunks. Set `delegation_mode` in the start message. The default deployment needs no API key.

| Mode | Behavior |
| --- | --- |
| `disabled` | Suppress structured previews and task submission. Raw debugging output can still include the tags and task text. |
| `preview` (default) | Return completed tasks in `delegations` without contacting a provider. |
| `execute` | Submit completed tasks to the configured workers. The server rejects execution when `DUPLEX_LLADA_LIVE_DELEGATION=0`. The browser also checks worker readiness. |

To enable execution, copy `config/responses_backend.example.json` to `config/responses_backend.json`. Configure a Responses-compatible endpoint, its available tools, the default model, allowed and selectable models, and fallbacks. Configure search only when the endpoint supports it.

Store the credential in the local file referenced by `key_file` and restrict read access. Set `DUPLEX_LLADA_LIVE_DELEGATION=1` in `config/local.env`, restart the service and select execution in the UI. Execution sends the task text to the configured provider. Keep `raw`, `token_ids`, task bodies and debugging events private.

## Operations

### Separate process startup

Use this sequence **instead of** the combined launcher if you manage each service independently. Start from a fresh instance.

```bash
source config/local.env
mkdir -p logs results
nohup bash scripts/start_selfspec_engine.sh >logs/engine.log 2>&1 </dev/null &
echo $! >results/engine.pid
bash scripts/start_speech_pool.sh
runtime/sglang/bin/python scripts/wait_ready.py engine "$DUPLEX_CLOVER_URL"
bash scripts/start_llada_live.sh --harness-only
```

The engine listens on port 18895, the speech pool on 18891, the first Talker worker on 18941, the front end on 18892 and the Web UI on 18884. Use distinct directories and ports for concurrent instances. Update both the port and the corresponding URL when overriding a default.

### Latency and memory

- **Thinker.** Eight streaming sessions retain request rows between chunks. With `DUPLEX_CLOVER_BATCH_SIZE=4`, the engine reserves 12 rows including space for a new microbatch. Supported batch sizes are 1–4. A single active call runs immediately. Concurrent calls can wait up to 2 ms for batching. The default KV pool holds 262,144 tokens with a per-session capacity of 32,768.
- **Audio and prefill.** Left8 groups requests by visible history. `LLADA_LIVE_SHORT_PREFILL=1` replays CUDA graphs for compatible audio updates. Other shapes, including some task injections, use ordinary forward passes. Set it to 0 to isolate the impact of short-prefill graphs. Model or prompt changes can trigger compilation on the first call.
- **Talker.** One worker runs eight slots. With `DUPLEX_MTP_PIN_FIRST_FRAMES=4`, Talker and Acoustic can batch up to eight opening frames from different streams when all KV lengths fit within 64 positions. Collection takes at most 2 ms. Once four rows are ready, the scheduler waits at most another 0.35 ms for a fifth within that window. Mixed or longer inputs and later frames use batches of up to four in arrival order. Later frames use `DUPLEX_MTP_BATCH_WAIT_MS=3`. Try 1–2 ms at low concurrency.
- **CUDA graphs.** SGLang warms batch sizes one through four at KV lengths 64, 192, 384 and 512. Sizes five through eight use only the 64-position bucket, up to the worker's slot count. Lengths above 512 use eager execution.
- **Long speech.** `DUPLEX_MTP_REINDEX_STRIDE=48` periodically compacts the history while retaining the prefix, up to 64 initial frames and 256 recent frames. MTP retains the prefix and 32 recent frames. Set the stride to 0 to compact only at segment boundaries. This changes visible history and can affect rhythm or pronunciation. It does not require rebuilding engines.
- **Playback.** `DUPLEX_PLAYBACK_LEAD_MS` caps unacknowledged PCM across replies between 200 and 2,000 ms. The server can still synthesize ahead. The browser adds a 200 ms initial scheduling buffer. Restart the gateway after changing the lead and check `/api/status`.

### Access and retention

Set `DUPLEX_RECORDING_MODE` before starting the Web service. The browser learns the policy from `/api/status` and the WebSocket ready event. In every mode, live audio still reaches the Thinker for inference. Task events, text and diagnostic metrics have separate retention settings.

| Mode | Browser | Recording endpoints |
| --- | --- | --- |
| `off` (default) | No call recorder or microphone snippets | Disabled |
| `local` | Review or download before refreshing the page | Disabled |
| `server` | Upload after hangup and load shared history | Enabled for all clients with access |

Changing modes leaves previously saved files on disk. The UI listens on loopback and has no built-in authentication or per-user isolation. In server mode, anyone with access can read saved calls. For a shared service, use HTTPS, authentication, WebSocket proxying and isolated recording access. Set `DUPLEX_UI_PUBLIC_BASE` to the exact browser origin and path prefix, including the trailing slash. Keep the native engine and its sampling controls private.

Obtain consent for recording and define retention for conversations, raw events, tasks, backups and logs. Keep these files outside published source packages.

| Location | Data |
| --- | --- |
| `config/local.env`, `config/*.key`, `config/responses_backend.json` | Local configuration and provider credentials |
| `DUPLEX_STATE_DB`, `DUPLEX_STATE_BACKUP_DIR` | SQLite task and event state, backup copies |
| `DUPLEX_RECORDINGS_DIR` | Call audio and recording metadata |
| `results/`, `logs/` | Process IDs, benchmark transcripts, diagnostics and service logs |

### Stop or upgrade

Stop accepting new calls. Wait until `/health` shows zero sessions, an empty `gateway_sessions` mapping and no active TTS slots. Check the command line and working directory of each PID in `results/` before stopping that instance's Web gateway, background workers, front end, speech pool, Talker workers and engine in order. Keep the previous configuration, model view and model snapshot until a new instance passes the call checks. Use new directories when rebuilding environments or changing model weights.

## Check a standalone release

From a clean Git checkout, run these commands from the SGLang directory. The source archive keeps this guide and the example together without development history or machine-local files. Check the unpacked archive before installing or running the service. The checks use Python 3.10 or newer and the standard library.

```bash
stage=$(mktemp -d)
mkdir "$stage/source"
git -C "$(git rev-parse --show-toplevel)" archive --format=tar.gz -o "$stage/llada-live.tar.gz" HEAD sglang web
tar -xzf "$stage/llada-live.tar.gz" -C "$stage/source"
python3 scripts/verify_release.py --source "$stage/source/sglang"
```

Add `--deny-file /path/to/private-patterns.txt` for additional private strings, one per line. Keep that file outside the release.
