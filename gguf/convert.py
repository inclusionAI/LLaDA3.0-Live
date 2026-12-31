"""Export the causal Thinker with the upstream BailingMoE3 converter."""
import argparse
import json
from pathlib import Path

import gguf
from conversion.bailingmoe3 import BailingMoeV3Model

PREFIX = "thinker.language_model."


class LiveThinker(BailingMoeV3Model):
    model_arch = gguf.MODEL_ARCH.BAILINGMOE3

    @classmethod
    def filter_tensors(cls, item):
        name, gen = item
        if name.startswith(("thinker.audio_encoder.", "thinker.multi_modal_projector.")):
            return None
        if not name.startswith(PREFIX):
            raise ValueError(f"Unexpected tensor {name}")
        # Right context is used exclusively by bidirectional SelfSpec drafts.
        if name.endswith("_conv1d_right.weight"):
            return None
        return super().filter_tensors((name[len(PREFIX):], gen))

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if any(tag in new_name for tag in (
            ".ssm_conv1d_", ".ssm_a", ".ssm_dt.", ".ffn_gate_inp.", ".exp_probs_b.",
        )):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def set_vocab(self):
        # No dynamic modules or custom tokenizer code needed during conversion.
        spec = json.loads((self.dir_model / "tokenizer.json").read_text())
        model = spec["model"]
        if model["type"] != "BPE":
            raise ValueError("Expected the released byte-level BPE")
        size = self.hparams["vocab_size"]
        valid = self.hparams["self_spec_config"]["valid_vocab_size"]
        tokens = [f"[PAD{i}]" for i in range(size)]
        types = [gguf.TokenType.UNUSED] * size
        for token, i in model["vocab"].items():
            tokens[i], types[i] = token, gguf.TokenType.NORMAL
        for entry in spec["added_tokens"]:
            i = entry["id"]
            tokens[i] = entry["content"]
            types[i] = gguf.TokenType.CONTROL if entry["special"] else gguf.TokenType.USER_DEFINED
        if [i for i, t in enumerate(types) if t == gguf.TokenType.UNUSED] != list(range(valid, size)):
            raise ValueError("Tokenizer and valid vocabulary disagree")
        w = self.gguf_writer
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("bailingmoe")
        w.add_token_list(tokens)
        w.add_token_types(types)
        w.add_token_merges([" ".join(p) if isinstance(p, list) else p for p in model["merges"]])
        w.add_bos_token_id(self.hparams["bos_token_id"])
        w.add_eos_token_id(self.hparams["eos_token_id"])
        w.add_pad_token_id(self.hparams["pad_token_id"])
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
        w.add_uint32("llada_live.valid_vocab_size", valid)
        w.add_string("llada_live.mode", "ar")
        template = self.dir_model / "chat_template.jinja"
        if template.exists():
            w.add_chat_template(template.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("thinker", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    config = json.loads((args.thinker / "config.json").read_text())
    text = config["thinker_config"]["text_config"]
    if config["model_type"] != "llada3_live" or text["num_nextn_predict_layers"]:
        raise ValueError("Expected the released LLaDA3 Live Thinker")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    LiveThinker(args.thinker, gguf.LlamaFileType.MOSTLY_BF16, tmp,
                model_name="LLaDA3.0-Live Thinker", hparams=text).write()
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
