"""Top-k rejection sampling for streaming, single-active-request CLOVER.

The regular SGLang prefill picks the state greedily. Each subsequent verify
row predicts the token *after* that row's input. Only the committed speech
prefix may escape this round. Draft and target use separate filtered supports.

The ID-aligned correction follows the SGLang Clover reference implementation
(dllm/clover_rejection.py, revision 72d946e02953b21d8d7644474ffd777fbafb01a3).
"""

from typing import NamedTuple

import torch


class Distribution(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor

    def draw(self, coins):
        cdf = self.weights.cumsum(-1)
        cutoff = coins.unsqueeze(-1) * cdf[..., -1:]
        index = (cdf <= cutoff).sum(-1, keepdim=True)
        last = (cdf < cdf[..., -1:]).sum(-1, keepdim=True)
        return self.ids.gather(-1, index.minimum(last)).squeeze(-1)


def filtered(logits, temperature, top_k, top_p):
    # Compute the CDF on the full softmax mass before top-k renormalization.
    probs = (logits.float() / temperature).softmax(-1)
    weights, ids = probs.topk(top_k, dim=-1)
    weights.masked_fill_(weights.cumsum(-1) - weights > top_p, 0)
    return Distribution(ids, weights / weights.sum(-1, keepdim=True))


def rejection_accept(target, proposal, tokens, coins, final_coin):
    """Accept a contiguous prefix, then emit the correction or full bonus."""
    word = tokens.unsqueeze(-1)
    p = (target.weights[:-1] * (target.ids[:-1] == word)).sum(-1)
    q = (proposal.weights * (proposal.ids == word)).sum(-1)
    accepted = (coins * q < p).long().cumprod(0).sum()
    # Match by token ID, since the two top-k lists need not even overlap.
    ids = target.ids.index_select(0, accepted.view(1))[0]
    weights = target.weights.index_select(0, accepted.view(1))[0]
    j = accepted.clamp_max(tokens.numel() - 1).view(1)
    match = ids[:, None] == proposal.ids.index_select(0, j)
    aligned = (match * proposal.weights.index_select(0, j)).sum(-1)
    residual = (weights - aligned).clamp_min(0)
    rejected = (accepted < tokens.numel()) & (residual.sum() > 0)
    bonus = Distribution(ids, torch.where(rejected, residual, weights)).draw(final_coin)
    return accepted, bonus


def speech_logits(logits, candidates, generated, policy):
    """Apply the AR speech policy independently to each proposed prefix."""
    # output_ids already includes the pending token at candidates[0].
    if (
        generated[0] not in policy["states"]
        or policy["private"]
        or any(t in policy["stop"] for t in generated)
    ):
        return None
    width, vocab = logits.shape
    device = logits.device
    special = policy["special"]
    control = torch.zeros(vocab, dtype=torch.bool, device=device)
    control[special] = True
    best = logits.argmax(-1, keepdim=True)
    stop = torch.zeros_like(control)
    stop[policy["stop"]] = True
    forced = control[best] | (stop[candidates].cumsum(0)[:, None] > 0)
    scores = logits.float().clone()
    if policy["penalty"] != 1:
        history = policy["history"] + [t for t in generated[1:] if t not in special]
        # Track the most recent window of ordinary IDs. Attributes and other
        # special IDs consume no space, even within the current draft.
        prior = candidates.new_tensor(history[-policy["window"] :])
        ids = torch.cat((prior, candidates[1:]))
        ordinary = ~control[ids]
        rank = ordinary.long().cumsum(0)
        end = torch.arange(width, device=device)[:, None] + prior.numel()
        visible = torch.arange(ids.numel(), device=device) < end
        lengths = torch.cat((rank.new_zeros(1), rank))[end]
        recent = visible & ordinary & (rank > lengths - policy["window"])
        # Duplicate IDs must incur the penalty exactly once.
        # Send invisible entries to a reserved control ID. It cannot be a
        # spoken ID. Every duplicate writes the same original score once.
        index = torch.where(recent, ids, policy["eos"])
        values = scores.gather(1, index)
        changed = torch.where(
            values < 0, values * policy["penalty"], values / policy["penalty"]
        )
        scores.scatter_(1, index, torch.where(recent, changed, values))
    winner = scores.gather(1, best)
    scores.masked_fill_(control | forced, -torch.inf)
    return scores.scatter_(1, best, winner)


class RejectionRound:
    """One preview and verify. Keep all temporary state local to the forward."""

    def __init__(self, request, logits, pending, width):
        self.request = request
        self.policy = policy = request.sampling_params.custom_params
        self.params = policy["temperature"], policy["top_k"], policy["top_p"]
        if not (
            0 < self.params[0] <= 2
            and 2 <= self.params[1] <= 64
            and 0 < self.params[2] <= 1
            and 1 <= policy["penalty"] <= 2
            and 1 <= policy["window"] <= 1024
        ):
            raise ValueError("Invalid duplex sampling parameters")
        generated = request.output_ids
        if not generated or width < 2 or logits.shape[0] != 1:
            raise ValueError(
                "Duplex rejection expects one active request and verify width >= 2"
            )
        self.generated = list(generated)
        self.coins = torch.rand(2 * width - 1, device=logits.device)
        self.proposal = filtered(logits[0, 1:width], *self.params)
        draft = self.proposal.draw(self.coins[: width - 1])
        self.candidates = torch.cat((pending.reshape(1), draft)).view(1, width)

    def verify(self, logits):
        candidates = self.candidates[0]
        scores = speech_logits(logits[0], candidates, self.generated, self.policy)
        if scores is None:
            # Private or non-speaking blocks use the exact greedy target.
            best = logits[0].argmax(-1, keepdim=True)
            target = Distribution(best, torch.ones_like(best, dtype=torch.float32))
        else:
            target = filtered(scores, *self.params)
        if not (
            torch.isfinite(target.weights).all()
            & torch.isfinite(self.proposal.weights).all()
        ):
            raise ValueError("Invalid CLOVER sampling distribution")
        width = candidates.numel()
        accepted, bonus = rejection_accept(
            target,
            self.proposal,
            candidates[1:],
            self.coins[width - 1 : -1],
            self.coins[-1],
        )
        # Never publish KDA states beyond a stop or the remaining token budget.
        # The last emitted ID is pending and has no committed KV yet.
        pos = torch.arange(width, device=candidates.device)
        emitted = torch.where(pos < accepted, candidates.roll(-1), bonus)
        stop = torch.where(emitted == self.policy["eos"], pos, width).amin()
        remaining = self.request.sampling_params.max_new_tokens - len(self.generated)
        accepted = accepted.minimum(stop).clamp_max(remaining - 1)
        bonus = emitted.gather(0, accepted.view(1))
        return accepted.int().view(1), bonus, emitted.view(1, width)
