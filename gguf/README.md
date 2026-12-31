# LLaDA3.0-Live · GGUF

Run from the **repository root**. Follow the [GGUF cookbook](../docs/cookbook/llada_live_gguf.md)
to build the native library and make a single Web call. Download GGUF weights from
[Hugging Face](https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF) or [ModelScope](https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live-GUFF).
Choose one Thinker, one audio encoder and one Talker from the same snapshot.
See the [weight guide](model-card.md) for size and precision options. Keep the sibling `hf/` and `web/`
directories for the shared protocol and Web server. The native runner
uses the dependencies in [requirements.txt](requirements.txt).

| Task | Entry points |
| --- | --- |
| Run a WAV, test the device or start the Web demo | [run.py](run.py), [placement.py](placement.py), [preflight.py](preflight.py) |
| Trace streaming audio and turn decisions | [session.py](session.py), [duplex_common.py](duplex_common.py) |
| Inspect the native bridge | [live.cpp](live.cpp) for llama.cpp, [speech.cpp](speech.cpp) for GGML speech graphs |
| Check the installation | [test_ggml.py](test_ggml.py), [test_startup.py](test_startup.py), [check_web.py](check_web.py) |
| Compare backends or profile a workload | [check_backend.py](check_backend.py), [compare_runtime.py](compare_runtime.py), [profile_decode.py](profile_decode.py), [profile_talker.py](profile_talker.py) |
| Prepare weights | [convert.py](convert.py), [calibrate.py](calibrate.py), [mix.py](mix.py), [quantize_audio.py](quantize_audio.py) |
| Replay with experimental MLX kernels | [MLX cookbook](../docs/cookbook/llada_live_mlx.md) |

The conversion tools, PyTorch reference and comparison tests have extra
dependencies. Keep them in a separate environment when validating a
PyTorch-free deployment. Python imports the upstream `gguf` package from
the pinned llama.cpp checkout. Keep this directory free of an
`__init__.py` at its root.
