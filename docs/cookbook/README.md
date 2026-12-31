# Deployment cookbooks

Start with a clean shell for each runtime. The guides live with their implementations so each source archive includes its own setup and test commands.

| Goal | Working directory | Guide |
| --- | --- | --- |
| Start a local voice call or replay a WAV file with GGUF | Repository root | [llama.cpp + GGML](llada_live_gguf.md) |
| Replay a WAV file on Apple silicon | Repository root | [MLX (experimental)](llada_live_mlx.md) |
| Start a browser call on one GPU | `hf/` | [HF Web demo](../../hf/docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu) |
| Replay a recording on one GPU | `hf/` | [Transformers and PyTorch](../../hf/docs/cookbook/llada_live_hf.md) |
| Stream PCM through a Python session | `hf/` | [Python API](../../hf/docs/cookbook/llada_live_hf.md#python-api) |
| Deploy a browser demo with eight synthesis slots on two GPUs | `sglang/` | [SGLang and SGLang-Omni](../../sglang/docs/cookbook/llada_live.md) |
| Verify sustained playback and interruptions | `sglang/` | [Eight synchronized calls](../../sglang/docs/cookbook/llada_live.md#verify-eight-calls) |
| Control a Mac by voice and revise tasks during execution | `examples/agent_venus/` | [Voice-guided desktop tasks](../../examples/agent_venus/README.md) |

## Use one checkpoint

For llama.cpp and MLX, [select GGUF weights](llada_live_gguf.md#get-the-weights) in a separate directory. For MLX, [prepare the Thinker cache](llada_live_mlx.md#prepare-one-cache) before replay.

For HF and SGLang, download a single [Hugging Face snapshot](https://huggingface.co/inclusionAI/LLaDA3.0-Live) outside the checkout. Replace REVISION with a reviewed commit hash. Use a new destination for every revision. The local path works offline after download.

```bash
python -m pip install huggingface_hub
export MODEL_ROOT=/path/to/LLaDA3.0-Live
hf download inclusionAI/LLaDA3.0-Live --revision REVISION --local-dir "$MODEL_ROOT"
```

The [HF implementation](../../hf/llada_live_thinker/) loads the local model classes. SGLang uses its own kernels and shares the same protocol, prompt and processor code. Both runtimes work with a Thinker directory containing only model data. Keep the full snapshot when using Transformers Auto classes outside this repository.

| Path in the snapshot | Used for |
| --- | --- |
| `thinker/` | AR and SelfSpec weights, tokenizer and processor assets, protocol configuration and default prompt |
| `talker/` | One checkpoint for the speech model, predictor and waveform decoder, plus voice settings and tokenizer |
| `router/` | Paired vocabulary mapping for incremental token routing in SGLang |

Pass `--model-root "$MODEL_ROOT"` to `hf/run_duplex.py`. In `sglang/config/local.env`, set `DUPLEX_MODEL_ROOT` to the same absolute path. Keep the snapshot layout intact when changing versions.

## Export one implementation

Run from the repository root. Keep the shared [browser client](../../web/index.html) next to the chosen runtime. After extraction, run HF or SGLang from its own directory. Run the GGUF and MLX examples from the extraction root with the shared `hf/` sources in place.

```bash
git archive --format=tar.gz -o llada-live-hf.tar.gz HEAD hf web
git archive --format=tar.gz -o llada-live-sglang.tar.gz HEAD sglang web
git archive --format=tar.gz -o llada-live-gguf.tar.gz HEAD gguf hf web LICENSE LEGAL.md \
  docs/cookbook/llada_live_gguf.md docs/cookbook/llada_live_mlx.md
```

To run a complete source check, follow the [release instructions](../../CONTRIBUTING.md#release-checks).
