"""Build a config/tokenizer view of LLaDA-Live weights for native SGLang execution."""

import argparse
import json
from pathlib import Path


def prepare(model, destination):
    source = Path(model)
    config = json.loads((source / "config.json").read_text())
    protocol = json.loads((source / "duplex_protocol.json").read_text())
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Use a separate directory for the native text configuration")
    if not (source / "model.safetensors").is_file():
        raise FileNotFoundError(source / "model.safetensors")
    for directory in (source, destination):
        if any(directory.glob("*.safetensors.index.json")) or any(
            path.name != "model.safetensors" for path in directory.glob("*.safetensors")
        ):
            raise ValueError("Expected only model.safetensors")
    destination.mkdir(parents=True, exist_ok=True)
    text_config = dict(config["thinker_config"]["text_config"])
    text_config.update(
        model_type="bailing_hybrid",
        architectures=["BailingMoeV3ForCausalLM"],
        torch_dtype="bfloat16",
    )
    if text_config.get("rope_scaling") is None:
        text_config["rope_scaling"] = {
            "rope_type": "default",
            "rope_theta": text_config["rope_theta"],
        }
    (destination / "config.json").write_text(json.dumps(text_config, indent=2))
    # Expose only the data used by the native text engine.
    for name in (
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
    ):
        path = source / name
        if not path.is_file():
            continue
        target = destination / path.name
        if target.is_symlink() and target.resolve() != path.resolve():
            target.unlink()
        if not target.exists():
            target.symlink_to(path.resolve())
    print(json.dumps({"native_model": str(destination), "protocol": protocol}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/duplex_llada_live_native")
    parser.add_argument("--model", required=True, help="Multimodal checkpoint directory")
    args = parser.parse_args()
    prepare(args.model, args.output)
