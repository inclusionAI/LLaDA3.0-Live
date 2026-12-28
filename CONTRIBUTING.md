# Contributing

Use separate Python environments for [HF](hf/README.md) and [SGLang](sglang/README.md). Run each test suite from its own directory. See the [cookbooks](docs/cookbook/README.md) for dependencies, GPU tests and release instructions.

## Shared code

Edit Thinker code in `hf/llada_live_thinker/`. Keep weights, tokenizers, the default prompt, protocol settings and vocabulary tables in the model snapshot. Test changes against a pinned revision. The source on the left is authoritative. The other implementation includes a byte-identical copy so either runtime can be installed independently. Keep the shared browser assets, audio controls and client tests in `web/` beside the selected runtime. These files have no cross-tree imports or symlinks.

| Edit here | Standalone copy |
| --- | --- |
| `hf/llada_live_thinker/duplex_protocol.py` | `sglang/src/duplex_live/duplex_protocol.py` |
| `hf/llada_live_thinker/system_prompt.py` | `sglang/src/duplex_live/system_prompt.py` |
| `hf/llada_live_thinker/processing_llada_live.py` | `sglang/src/duplex_live/processing_llada_live.py` |
| `sglang/src/duplex_live/talker_instruct.py` | `hf/llada_live_tts/instruct.py` |
| `sglang/src/talker/mtp_streaming/checkpoint.py` | `hf/llada_live_tts/checkpoint.py` |
| `sglang/src/talker/mtp_streaming/graphs.py` | `hf/llada_live_tts/graphs.py` |
| `sglang/src/talker/text_normalization.py` | `hf/llada_live_tts/text_normalization.py` |

Run `python3 scripts/sync_shared.py --write` from the root after editing a source. Review and commit both paths. Run without `--write` to detect drift. Keep scheduler, device selection, caching and runtime-specific kernel overrides in the individual implementations.

## Publish the Thinker source with a checkpoint

For a standalone Transformers Auto release, stage the checkpoint, processor assets and configuration in a separate directory. Use the same model revision as the runtime tests. The following commands copy the Python modules and notices into that staging directory, then verify the result. They leave weights and configuration unchanged.

```bash
python3 scripts/sync_shared.py --thinker-dir "$STAGE/thinker" --write
python3 scripts/sync_shared.py --thinker-dir "$STAGE/thinker"
```

## Test each runtime

- From `hf/`, run `python -m pytest -q tests` with pytest installed. Set `LLADA_LIVE_MODEL` and `LLADA_LIVE_AUDIO` to enable checkpoint tests.
- From `sglang/`, run `bash scripts/test.sh`. See the [serving contributor guide](sglang/CONTRIBUTING.md) for browser and performance checks.
- For changes to the shared files, run both suites and replay the same input on each runtime.

## Release checks

Run from the repository root with Python 3.12. The verifier checks a clean archive of committed files, including both component manifests, the shared sources and the project assets. It accepts an optional `--deny-file` with additional private strings, one per line.

```bash
stage=$(mktemp -d)
git archive HEAD | tar -xf - -C "$stage"
python3 -B scripts/verify_release.py --source "$stage"
```

Keep private configuration, recordings, credentials and model weights outside source archives.
