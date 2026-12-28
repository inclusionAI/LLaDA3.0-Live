# Control a Mac by voice with LLaDA3.0-Live and Agent-Venus

[Cookbooks](../../docs/cookbook/README.md) · [Agent-Venus source](https://github.com/inclusionAI/Agent-Venus) · Hugging Face [35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B) and [125BA6B](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B)

Speak a task, watch the GUI agent work, then change your mind mid-task. LLaDA3.0-Live keeps listening while Agent-Venus sees the main display, selects actions and checks the result. The Mac runs a small Python client. You can use your own apps and give a different instruction on every run.

## Start on macOS

You need Python 3.12 and two running model endpoints. If you have weights only, [start the servers first](#start-the-servers). No additional desktop agent is required.

1. Use a disposable Mac account with an empty TextEdit document on the main display. Close private windows and disable notifications. In **System Settings → Privacy & Security**, allow Terminal to use Microphone, Screen & System Audio Recording and Accessibility. Reopen Terminal after permission changes.
2. Double-click [run.command](run.command) or run the command below from the repository root. The launcher installs its Python dependencies once and caches the two public Agent-Venus prompt and tool files under `~/Library/Caches/LiveVenus`. Review the displayed endpoints, then type `START` to authorize this session.
3. Focus TextEdit. When you see **Listening**, speak your own task in Mandarin. You can revise it while the agent works.

```bash
cd examples/agent_venus
./run.command
```

**Hold Esc to stop the session** or use Ctrl+C in Terminal. If macOS blocks global keys, check Input Monitoring. Voice corrections depend on the model producing a new delegation. The client cancels pending actions when it receives one. It cannot reverse input already delivered. Use the keyboard for an immediate stop.

**What you authorize.** The Live endpoint receives continuous microphone audio and the [desktop prompt](desktop_prompt.txt). Agent-Venus receives the delegated task, main-display screenshots, tools and recent task and action history. Actions run automatically, including mouse input, typing and clipboard changes. The prompt asks the model to defer sensitive actions to you. It cannot guarantee safe behavior. Stay present and use only non-sensitive test data and trusted endpoints. Keep credentials, payments and real messaging out of the session.

## Check the connection without sharing your desktop

Run these commands from `examples/agent_venus`. Choose either test.

| Command | Audio | What the GUI model sees and does |
| --- | --- | --- |
| `./run.command --smoke` | Mandarin synthesized locally by macOS Tingting. The microphone stays off. | Sees a rendered test view, predicts a click, then checks the green result in a fresh image. |
| `./run.command --button` | Live microphone. Say “点击蓝色按钮。” | Same isolated AppKit window. Only the test button accepts pointer input. |

Both tests use both model services. Keep the button window in front. Success requires a click delivered to the window, a green button and a later `Finished` decision. If Tingting is unavailable, install the voice in macOS or use `--button --wav test.wav` with a synthetic 16 kHz mono PCM16 WAV.

## Connect to existing endpoints

| Setting | Default | Alternatives |
| --- | --- | --- |
| `LIVE_RUNTIME` | `hf` | `web` for the HF or SGLang conversation gateway |
| `LIVE_URL` | `ws://127.0.0.1:18777` for HF | Web defaults to `ws://127.0.0.1:18884/api/conversation` |
| `VENUS_BASE_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible Chat Completions base URL including `/v1` |
| `VENUS_MODEL` | `inclusionAI/Agent-Venus-35BA3B` | Use the model ID exposed by your server |
| `VENUS_API_KEY` | `EMPTY` | Set in your shell if the GUI endpoint requires authentication |
| `VENUS_REPO` | Fetch and verify pinned files | Path to an existing Agent-Venus checkout |

Use TLS for remote endpoints or forward them to loopback. The client rejects redirects. For a non-default configuration, set the variables in Terminal and launch from the same shell. The native HF socket provides text and delegations. Start it with `--prompt-preset gui` or use the launcher below. The client preserves the server prompt unless you pass `--system-prompt FILE`.

For speech playback, use the [HF Web demo](../../hf/docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu) or [SGLang Web gateway](../../sglang/docs/cookbook/llada_live.md#conversation-protocol) with a Talker and headphones. The Web client reads the GUI prompt from the gateway’s `/api/status` endpoint and falls back to [desktop_prompt.txt](desktop_prompt.txt) for snapshots without a GUI preset. An explicit `--system-prompt FILE` takes precedence. The Web client requires preview mode to prevent a second backend from executing the same task.

```bash
./run.command --runtime web --smoke
./run.command --runtime web
```

## Start the servers

Skip this section when your team already serves both models. For a Linux host with two suitable GPUs and Bash 4.3+, prepare the [HF environment and duplex Thinker export](../../hf/docs/cookbook/llada_live_hf.md) and a separate [Agent-Venus serving environment](https://github.com/inclusionAI/Agent-Venus) with vLLM supporting the Qwen4 tool and reasoning parsers. Use trusted weights only. The launcher enables custom model code. From the unified checkout on the GPU host, adjust the paths and run the following commands.

```bash
export MODEL_ROOT=/path/to/live-snapshot  # or set MODEL_PATH to the thinker directory
export LIVE_PYTHON="$PWD/hf/.venv/bin/python"
export VLLM_BIN=/path/to/venus-env/bin/vllm
# Optional local path to the 35BA3B weights
# export VENUS_WEIGHTS=/path/to/Agent-Venus-35BA3B
LIVE_GPU=0 VENUS_GPU=1 ./examples/agent_venus/serve.sh
```

The launcher selects the snapshot’s GUI prompt when available and otherwise loads `desktop_prompt.txt`. Wait for `HF_DUPLEX_READY` and vLLM to finish startup. The launcher serves both on loopback and stops the pair on Ctrl+C. On your Mac, keep the following tunnel open in a separate terminal, replacing `user@gpu-host` with your host. Then use the default Mac commands above.

```bash
ssh -N -L 18777:127.0.0.1:18777 -L 8000:127.0.0.1:8000 user@gpu-host
```

For either Web demo, run the Web server from its cookbook and start Agent-Venus separately. Forward port `18884` instead of `18777` and keep the `8000` tunnel. Use `./run.command --runtime web` on the Mac.

## How a correction reaches the desktop

- [live_audio.py](live_audio.py) sends 400 ms audio blocks while receiving decisions and handling playback independently. [bridge.py](bridge.py) accepts completed delegations in stream order.
- [desktop.py](desktop.py) cancels the preceding task on a new delegation, keeps up to three prior images with same-session context, and asks Agent-Venus for the next action on a fresh image. It checks the batch against the 19 public tool schemas before execution. A stale response cannot issue another action.
- [macos.py](macos.py) maps coordinates from 0–999 to Quartz points, uses macOS keyboard shortcuts and releases held inputs on cancellation. The next model turn checks a new screenshot. A trailing `Screenshot` shares that capture. The default limit is 24 GUI model calls per delegation, adjustable with `--steps`.
- `Finished` and `CallUser` end GUI work on the current request. Review the result yourself. The client prints the result locally and does not send a GUI completion message back to Live.

## Local tests

From this directory, run `./run.command --help` once to prepare the Mac environment. Run `~/Library/Caches/LiveVenus/python-cpython-312/bin/python -B -m unittest test_desktop` with Python 3.12. The tests use loopback servers and mock desktop input. Set `VENUS_REPO` to an existing checkout for offline tool definitions.
