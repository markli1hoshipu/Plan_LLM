"""Local constrained AdamW updates for Self-CriTeach Eqs. (9)-(11)."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import TopPLogitsWarper


def reduce_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def nucleus(logits, labels, top_p):
    """Freeze pi_k's nucleus at each sampled prefix for the local likelihood ratio."""
    with torch.no_grad():
        if top_p == 1.0:
            return torch.ones_like(logits, dtype=torch.bool)
        kept = TopPLogitsWarper(top_p)(None, logits.detach()).isfinite()
        # KV-cache generation and teacher forcing can round boundary tokens differently.
        kept.scatter_(1, labels[:, None], True)
        return kept


def selected(logits, labels, kept):
    masked = logits.masked_fill(~kept, -torch.inf)
    return -F.cross_entropy(masked, labels, reduction="none").double().sum()


def policy_logp(hidden, head, labels, temperature, top_p):
    """Score generated tokens only, chunking the vocabulary projection for long outputs."""

    def score(h, target):
        logits = head(h).float() / temperature
        return selected(logits, target, nucleus(logits, target, top_p))

    parts = []
    for h, target in zip(hidden.split(128), labels.split(128), strict=True):
        parts.append(
            checkpoint(score, h, target, use_reentrant=False)
            if torch.is_grad_enabled()
            else score(h, target)
        )
    return torch.stack(parts).sum()


def forward_kl(new_logits, old_logits):
    """KL(pi || pi_k) over the entire vocabulary, summed over sampled prefixes."""
    # A 1e-6 AdamW step can produce divergence below FP32 roundoff.
    new = new_logits.double().log_softmax(-1)
    old = old_logits.double().log_softmax(-1)
    return (new.exp() * (new - old)).sum().clamp_min(0.0)


@torch.no_grad()
def candidate_stats(hidden, head, old_hidden, old_weight, labels, temperature, top_p):
    # Qwen3 and Llama both have a bias-free output projection.
    total = torch.zeros(2, dtype=torch.double, device=hidden.device)
    for h, previous, target in zip(
        hidden.split(128), old_hidden.split(128), labels.split(128), strict=True
    ):
        new = head(h).float() / temperature
        old = F.linear(previous, old_weight).float() / temperature
        mask = nucleus(old, target, top_p)
        total[0] += selected(new, target, mask) - selected(old, target, mask)
        total[1] += forward_kl(new, old)
    return total


def evaluate_step(log_ratios, kls, rewards, costs, beta, threshold, delta):
    """Sampled surrogate objective and feasibility on the current rollout batch."""
    change = log_ratios.double().expm1()
    kl = float(kls.mean())
    old_cost = float(costs.mean())
    cost = float((log_ratios.double().exp() * costs).mean())
    gain = float((change * rewards).mean()) - beta * kl
    finite = all(math.isfinite(v) for v in (cost, gain, kl))
    # Outside the budget use a recovery step. Strict improvement is required.
    if old_cost > threshold:
        useful = old_cost - cost > beta * kl
    else:
        useful = cost <= threshold and gain > 0
    return finite and 0 <= kl <= delta and useful, kl, gain, cost


class ConstrainedAdamW:
    """Each parameter has one optimizer owner. Replicas share one accepted step."""

    def __init__(self, model, lr, world, rank):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.world, self.rank = world, rank
        loads = [0] * world
        self.owners = {}
        for p in sorted(self.params, key=lambda x: x.numel(), reverse=True):
            owner = loads.index(min(loads))
            self.owners[p] = owner
            loads[owner] += p.numel()
        self.owned = [p for p in self.params if self.owners[p] == rank]
        if not min(loads):
            raise ValueError("More workers than trainable parameter tensors")
        self.optimizer = torch.optim.AdamW(self.owned, lr=lr, foreach=False)

    def sync_gradients(self):
        # Gradients already include the global 1/n factor. No per-rank averaging.
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            reduce_sum(p.grad)

    def cost_gradient(self):
        self.sync_gradients()
        gradient = [p.grad for p in self.owned]
        for p in self.params:
            p.grad = None
        return gradient

    @torch.no_grad()
    def project(self, direction, cost_grad, slack):
        """Closest displacement satisfying b^T step <= d - C in the linear model."""
        if cost_grad is None:
            return
        dots = torch.zeros(2, device=self.owned[0].device, dtype=torch.double)
        for change, grad in zip(direction, cost_grad, strict=True):
            b = grad.flatten()
            dots[0] += b.dot(change.flatten())
            dots[1] += b.dot(b)
        slope, norm2 = reduce_sum(dots).tolist()
        if slope > slack and norm2 > 0.0:
            for change, grad in zip(direction, cost_grad, strict=True):
                change.add_(grad, alpha=-(slope - slack) / norm2)

    @torch.no_grad()
    def propose(self, max_norm, cost_grad, slack, attempts, assess):
        """Run a real AdamW step. Restore both weights and moments on rejection."""
        self.sync_gradients()
        norm = torch.nn.utils.clip_grad_norm_(self.params, max_norm, error_if_nonfinite=True)
        for p in self.params:
            if self.owners[p] != self.rank:
                p.grad = None
        original = [p.detach().clone() for p in self.owned]
        state = self.optimizer.state
        saved = {
            p: {key: value.clone() for key, value in state[p].items()}
            for p in self.owned
            if p in state
        }
        accepted = False

        def publish():
            if self.world > 1:
                for p in self.params:
                    dist.broadcast(p.data, self.owners[p])

        try:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            direction = [p - old for p, old in zip(self.owned, original, strict=True)]
            self.project(direction, cost_grad, slack)
            for attempt in range(attempts):
                scale = 0.5**attempt
                for p, old, change in zip(self.owned, original, direction, strict=True):
                    p.copy_(old).add_(change, alpha=scale)
                publish()
                accept, kl, gain, cost = assess()
                if self.world > 1:
                    flag = torch.tensor(int(accept), device=norm.device)
                    dist.broadcast(flag, 0)
                    accept = bool(flag)
                if accept:
                    accepted = True
                    return {
                        "accepted": True,
                        "scale": scale,
                        "kl": kl,
                        "gain": gain,
                        "proposed_cost": cost,
                        "grad_norm": float(norm),
                    }
            return {"accepted": False, "scale": 0.0, "grad_norm": float(norm)}
        finally:
            if not accepted:
                for p, old in zip(self.owned, original, strict=True):
                    p.copy_(old)
                state.clear()
                state.update(saved)
                publish()
