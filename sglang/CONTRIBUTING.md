# Contributing

Keep the browser, model adapters and synthesis controller separated by the explicit protocol in [the LLaDA-Live cookbook](docs/cookbook/llada_live.md#conversation-protocol). Put implementation changes in `src/duplex_live`.

## Checks

Run these commands from the directory containing this file. Keep checks that require user audio, model weights or remote services in `benchmarks/`. Put deterministic cases in `tests/`. The test runner starts a separate interpreter per file to isolate global state.

```bash
python3 tests/test_duplex_protocol.py
# The full suite also needs the paired router assets.
export DUPLEX_LLADA_LIVE_MODEL=/path/to/LLaDA3.0-Live/thinker
bash scripts/test.sh
```

Use `PYTHON=/path/to/python bash scripts/test.sh` to select the native environment. Install Node.js to include the browser worklet tests. For performance changes report the GPU, number of calls, prompt and sampling settings, first two chunks, per-call tails, missed deadlines, TTS first packet and cancellation times. Use a consented test recording and share aggregate numbers.

## Before publication

- Keep machine-local configuration and saved calls outside the source archive. Check both file names and the contents of JSON metadata and launch examples.
- Build and check the [standalone archive](docs/cookbook/llada_live.md#check-a-standalone-release) from a committed tree. Publish only reviewed source and model artifacts.
- Run the source checks, the native tests and the intended GPU configuration from a fresh copy. Report any untested dependencies.
