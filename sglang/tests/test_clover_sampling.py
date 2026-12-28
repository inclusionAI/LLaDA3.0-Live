"""CPU tests for the duplex policy and the streamed CLOVER acceptance boundary."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.clover_sampling import (
    Distribution,
    RejectionRound,
    filtered,
    rejection_accept,
    speech_logits,
)
from duplex_live.duplex_protocol import MAX_DUPLEX_TOKENS
from duplex_live.speech_decode import SpeechDecoding


def policy(**overrides):
    return dict(
        dict(
            temperature=0.3,
            top_k=5,
            top_p=0.9,
            penalty=1.05,
            window=3,
            history=[1, 1, 2],
            states=[7, 8],
            special=[6, 7, 8, 9, 10, 11],
            stop=[9, 10],
            eos=11,
            private=False,
        ),
        **overrides,
    )


class SamplingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_first_rejection_aligns_by_id_and_skips_zero_mass(self):
        p = Distribution(
            torch.tensor([[3, 5], [5, 3], [7, 6]]),
            torch.tensor([[0.7, 0.3], [0.8, 0.2], [0.6, 0.4]]),
        )
        q = Distribution(
            torch.tensor([[5, 3], [3, 2]]), torch.tensor([[0.3, 0.7], [0.9, 0.1]])
        )
        n, bonus = rejection_accept(
            p, q, torch.tensor([5, 3]), torch.tensor([0.9, 0.8]), torch.tensor(0.0)
        )
        self.assertEqual((n.item(), bonus.item()), (1, 5))
        n, bonus = rejection_accept(
            p, q, torch.tensor([3, 3]), torch.tensor([0.9, 0.1]), torch.tensor(0.99)
        )
        self.assertEqual((n.item(), bonus.item()), (2, 6))

    def test_empirical_target_despite_distinct_proposals(self):
        p = Distribution(
            torch.tensor([[2, 4], [5, 1]]), torch.tensor([[0.75, 0.25], [0.5, 0.5]])
        )
        q = Distribution(torch.tensor([[4, 3]]), torch.tensor([[0.55, 0.45]]))
        count = 0
        for _ in range(3000):
            draft = q.draw(torch.rand(1))
            n, bonus = rejection_accept(p, q, draft, torch.rand(1), torch.rand(()))
            output = (draft[0] if n else bonus).item()
            self.assertIn(output, (2, 4))
            count += output == 2
        self.assertAlmostEqual(count / 3000, 0.75, delta=0.035)

    def test_verify_rows_equal_ar_before_sampling(self):
        engine = SimpleNamespace(
            ids={"response": 7, "backchannel": 8, "turn_eos": 9, "im_end": 11},
            delegation_open=10,
            delegation_close=None,
            special={6},
            attributes={},
            vocab=12,
            device="cpu",
            assigned_vocab=12,
        )
        ar = SpeechDecoding(engine)
        ar.active, ar.penalty, ar.window = True, 1.05, 3
        ar.histories["sid"] = [1, 1, 2]
        for prefix in ([7], [8, 4, 3], [7, 6, 1]):
            candidates = torch.tensor([prefix[-1], 1, 6, 3, 4, 1, 10, 2])
            logits = torch.randn(len(candidates), 12)
            actual = speech_logits(logits, candidates, prefix, policy())
            for i, row in enumerate(logits):
                expected = row.clone()
                ar.process(
                    expected, "sid", prefix + candidates[1 : i + 1].tolist(), False
                )
                torch.testing.assert_close(actual[i].softmax(0), expected.softmax(0))
        self.assertIsNone(speech_logits(logits, candidates, [7], policy(private=True)))
        self.assertIsNone(speech_logits(logits, candidates, [6], policy()))

    def test_stop_and_budget_cap_published_states(self):
        logits = torch.full((1, 4, 12), -100.0)
        logits[0, torch.arange(4), [1, 11, 2, 3]] = 100.0
        preview = logits.roll(1, dims=1)
        for budget, expected in ((12, [1, 11]), (2, [1])):
            req = SimpleNamespace(
                output_ids=[7],
                sampling_params=SimpleNamespace(
                    custom_params=policy(), max_new_tokens=budget
                ),
            )
            sampler = RejectionRound(req, preview, torch.tensor([7]), 4)
            accepted, bonus, emitted = sampler.verify(logits)
            self.assertEqual(emitted[0, : accepted.item() + 1].tolist(), expected)
            self.assertEqual(bonus.item(), expected[-1])
            self.assertEqual(req.output_ids, [7])

    def test_final_b8_round_keeps_both_frame_terminators(self):
        # State, five attributes and three body tokens have already been emitted.
        prefix = [7, 12, 13, 14, 15, 16, 1, 2, 3]
        req = SimpleNamespace(
            output_ids=prefix,
            sampling_params=SimpleNamespace(
                custom_params=policy(special=list(range(6, 17))),
                max_new_tokens=MAX_DUPLEX_TOKENS,
            ),
        )
        logits = torch.full((1, 8, 17), -100.0)
        logits[0, torch.arange(8), [4, 5, 10, 11, 1, 2, 3, 4]] = 100.0
        sampler = RejectionRound(req, logits.roll(1, dims=1), torch.tensor(prefix[-1]), 8)
        accepted, bonus, emitted = sampler.verify(logits)
        self.assertEqual(emitted[0, : accepted.item() + 1].tolist(), [4, 5, 10, 11])
        self.assertEqual(bonus.item(), 11)

    def test_top_p_before_renormalization(self):
        d = filtered(torch.tensor([[0.4, 0.3, 0.2, 0.1]]).log(), 1, 2, 0.55)
        torch.testing.assert_close(d.weights, torch.tensor([[4 / 7, 3 / 7]]))


if __name__ == "__main__":
    unittest.main()
