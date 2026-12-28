# LLaDA-Live

LLaDA-Live is a streaming voice assistant that can listen, reply, handle interruptions and delegate work during a call. The default deployment runs SGLang AR greedy decoding and an SGLang MTP Talker on two GPUs.

**[LLaDA-Live cookbook](docs/cookbook/llada_live.md)** covers installation through eight synchronized calls. Use the [same single-file Thinker as Transformers](docs/cookbook/llada_live.md#thinker-weights). In the combined repository, run `cd sglang` first. In a standalone archive, start in the directory containing this README.

| Task | Cookbook section |
| --- | --- |
| Set up a disconnected host | [Offline installation](docs/cookbook/llada_live.md#offline-installation) |
| Test streaming and interruptions | [Verify eight calls](docs/cookbook/llada_live.md#verify-eight-calls) |
| Switch to SelfSpec | [Choose a Thinker](docs/cookbook/llada_live.md#choose-a-thinker) |
| Synthesize speech on CPU or CUDA | [Standalone Talker](docs/cookbook/llada_live.md#run-the-talker-on-its-own) |
| Integrate a WebSocket client | [Conversation protocol](docs/cookbook/llada_live.md#conversation-protocol) |

The UI is in Chinese. It serves saved calls without built-in authentication. Read [Access and retention](docs/cookbook/llada_live.md#access-and-retention) before sharing a service.

## Check the installation without a GPU

The protocol test uses the bundled parser and runs without a checkpoint. Run from the directory containing this README.

```bash
python3 tests/test_duplex_protocol.py
```

## Project layout

| Directory | Contents |
| --- | --- |
| [src/duplex_live](src/duplex_live) | Session service, protocol, SGLang adapters, speech pipeline, web gateway and worker |
| [web](../web) | Browser client, playback and microphone worklet |
| [config](config) | Example settings and tool definitions |
| [scripts](scripts) | Environment setup, model preparation and launchers |
| [tests](tests) | Offline regressions using synthetic events and mock transports |
| [benchmarks](benchmarks) | Checks requiring model files or live local services |
| [src/talker](src/talker) | Streaming speech and MTP inference |
| [third_party](third_party) | SGLang serving extensions |

The serving adapter extends [SGLang](third_party/sglang/LICENSE) and SGLang-Omni for streaming audio and duplex sessions. See [Contributing](CONTRIBUTING.md).
