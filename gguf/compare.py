"""Compare on identical audio inputs and teacher-forced HF histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax

from reference import Thinker, audio_chunks
from native import Cache, VOCAB
from hf_duplex import load_model, load_tokenizer


@torch.inference_mode()
def reference(root, frames):
    model = load_model(root)
    tokenizer = load_tokenizer(root)
    with model.new_duplex_session(tokenizer) as call:
        system = call.protocol.system_ids(call.prompt["text"])
        for i, wave in enumerate(frames):
            ids, offset = call.protocol.chunk_ids(first=i == 0)
            vectors = call._encode(wave)
            embeds = model.get_input_embeddings()(call._tensor(ids))
            embeds[:, offset:offset + 5] = vectors
            args = {"inputs_embeds": embeds}
            for j in range(call.max_new_tokens + 1):
                logits = model(**args, past_key_values=call.cache, logits_to_keep=1).logits
                if j and token == call.protocol.im_end:
                    break
                scores = logits[0, -1, :VOCAB].float().cpu().numpy()
                scores[call.model.thinker.config.text_config.mask_token_id] = -np.inf
                token = int(scores.argmax())
                if not j:
                    yield "chunk", system, ids, offset, vectors[0].float().cpu().numpy()
                yield "token", token, scores
                args = {"input_ids": call._tensor([token])}
            else:
                raise ValueError("Incomplete HF turn")


def compare(root, profile, trace):
    model = Thinker(root, profile)
    mask = model.thinker.config.text_config.mask_token_id
    cache = Cache(model.native, 32768, model.threads)
    rows = []
    divergences = []
    try:
        for kind, *data in trace:
            if kind == "chunk":
                system, ids, offset, vectors = data
                if not cache.length:
                    cache.feed(system, output=False)
                x = cache.prefill(ids, offset, vectors)
                first = True
            else:
                token, y = data
                x[mask] = -np.inf
                keep = np.isfinite(y)
                a, b = x[keep], y[keep]
                ref = log_softmax(b)
                divergences.append(np.dot(np.exp(ref), ref - log_softmax(a)))
                cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                rows.append((first, token == x.argmax(), float(cosine)))
                first = False
                x = cache.feed([token])
    finally:
        cache.close()
    return dict(profile=profile, positions=len(rows),
                state_matches=sum(int(a and b) for a, b, _ in rows),
                chunks=sum(a for a, _, _ in rows),
                top1_matches=sum(int(b) for _, b, _ in rows),
                mean_kl=float(np.mean(divergences)),
                mean_cosine=float(np.mean([c for _, _, c in rows])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--tail", type=int, default=14)
    parser.add_argument("--profiles", nargs="+", default=["BF16", "Q8_0", "Q5_K_M", "Q4_K_M"])
    args = parser.parse_args()
    trace = list(reference(args.hf / "thinker", audio_chunks(args.audio, args.tail)))
    for profile in args.profiles:
        print(json.dumps(compare(args.model_root, profile, trace)), flush=True)
