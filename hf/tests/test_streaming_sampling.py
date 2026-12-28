"""CPU checks for speech-only sampling, corrected prefixes and session state."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llada_live_thinker.decoding_llada_live import (
    generate_tokens,
    Sampler,
    SpeechPolicy,
    reject,
)


def policy():
    ids = dict(response=7, backchannel=8, turn_eos=9, im_end=11, listen=0)
    return SpeechPolicy(
        ids, {6}, SimpleNamespace(opening=10, closing=12, depth=0), 14, "cpu", 1.1, 3
    )


class SpeechTest(unittest.TestCase):
    def test_scope_and_reset(self):
        p = policy()
        self.assertTrue(p.active([7]))
        self.assertTrue(p.active([8, 6]))
        for prefix in ([0], [7, 9], [8, 10], [7, 12]):
            self.assertFalse(p.active(prefix))
        p.tags.depth = 1
        self.assertFalse(p.active([7]))
        for reason in (
            dict(turn_eos=True),
            dict(state="listen"),
            dict(protocol_errors=["bad"]),
        ):
            result = dict(
                state="response",
                turn_eos=False,
                protocol_errors=[],
                text_token_ids=[1, 2, 3, 4],
            )
            p.finish(result)
            self.assertEqual(p.history, [2, 3, 4])
            p.finish(result | reason)
            self.assertEqual(p.history, [])

    def test_policy_matches_ar_for_each_hypothetical_prefix(self):
        p = policy()
        p.history = [1, 1, 2]
        for generated in ([7], [8, 6, 4, 4]):
            draft = torch.tensor([generated[-1], 1, 6, 3, 4, 1, 10, 2])
            original = torch.randn(
                len(draft), 14, generator=torch.Generator().manual_seed(152)
            )
            original[:, 3] = 4
            original[3, 6] = 6
            result = p.target(original.clone(), draft, generated)
            for i, row in enumerate(original):
                best = row.argmax().item()
                prefix = generated + draft[1 : i + 1].tolist()
                ref = row.clone()
                if best in p.special or not p.active(prefix):
                    ref.fill_(-torch.inf)
                    ref[best] = row[best]
                else:
                    history = p.history + [t for t in prefix[1:] if t not in p.special]
                    for t in set(history[-p.window :]):
                        ref[t] = (
                            row[t] * p.penalty if row[t] < 0 else row[t] / p.penalty
                        )
                    ref[list(p.special)] = -torch.inf
                torch.testing.assert_close(result[i].softmax(-1), ref.softmax(-1))

    def test_residual_and_full_acceptance(self):
        # First draft always accepted. Second draft rejected, residual is ID 2.
        q = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
        p = torch.tensor([[1.0, 0, 0], [0, 0.25, 0.75], [1.0, 0, 0]])
        for coin, expected in ((0.5, (1, 2)), (0.1, (2, 0))):
            n, next_id = reject(
                p,
                q,
                torch.tensor([0, 1]),
                torch.tensor([0.3, coin]),
                torch.tensor([0.0]),
            )
            self.assertEqual((n.item(), next_id.item()), expected)

    def test_clean_prefix_after_rejection_and_eos(self):
        class Cache:
            capacity = 512
            length = 4
            axis = torch.arange(512)

            def __init__(self):
                self.commits = []

            def advance(self, n):
                self.length += n

            def publish(self, records, count):
                self.commits.append(count.item())

        class Model:
            device = torch.device("cpu")
            config = SimpleNamespace(
                mask_token_id=13,
                max_position_embeddings=512,
                eos_token_id=11,
                self_spec_config=dict(block_size=8, valid_vocab_size=13),
            )

            def _run(self, x, cache, mode="clean", **kwargs):
                if mode == "clean":
                    # The runner must never sample a different leading state.
                    logits = torch.full((1, 14), -100.0)
                    logits[0, 7] = 0
                    logits[0, 8] = -0.001
                    return logits, None
                first = cache.length == 6
                if mode == "preview":
                    choices = [2] * 7 if first else [11] * 7
                else:
                    choices = [2, 3] + [2] * 6 if first else [11] * 8
                logits = torch.full((len(choices), 14), -100.0)
                logits[torch.arange(len(choices)), choices] = 100
                return logits, None

        for budget, tokens, commits in ((12, [7, 2, 3, 11], [1, 1]), (2, [7, 2], [1])):
            cache = Cache()
            sampler = Sampler(
                Model.config, True, 0.3, 4, 0.9, torch.Generator().manual_seed(9)
            )
            emitted, stats = generate_tokens(
                Model(),
                None,
                torch.zeros(2, 4),
                sampler,
                max_new_tokens=budget,
                stops={11},
                block_size=8,
                verify_width=8,
                speech_policy=policy(),
                past_key_values=cache,
                use_cuda_graph=False,
                streamer=None,
            )
            self.assertEqual(emitted.tolist(), tokens)
            self.assertEqual(cache.length, 6 + len(tokens))
            self.assertEqual(cache.commits, commits)
            self.assertEqual(stats["corrections"], int(budget == 12))


if __name__ == "__main__":
    unittest.main()
