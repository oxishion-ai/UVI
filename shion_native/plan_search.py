"""Bounded deterministic beam search over the native Shion plan decoder.

Completed plans require the model to emit EOS with a valid parser-checked
prefix. Ranking is the sum of *unmasked* neural log probabilities, including
EOS; this may favor shorter plans. No reference answer, execution trace or
task-specific heuristic participates in selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .constrained import PlanConstraint, _pieces
from .literals import MODE, bind
from .plan import PLAN_MODE, plan_prompt


@dataclass(frozen=True)
class SearchStats:
    forwards: int = 0
    checks: int = 0
    rejected: int = 0
    dead_ends: int = 0
    completed: int = 0
    peak_beam: int = 0
    budget_exhausted: bool = False


@dataclass(frozen=True)
class SearchResult:
    plan: str = ""
    stats: SearchStats = SearchStats()


@dataclass(frozen=True)
class _Hypothesis:
    score: float
    tokens: tuple
    raw: bytes
    cache: object


def _search(guide, propose, parts, *, eos, base, max_tokens, beam_width, max_forwards,
            branch_width, candidate_limit):
    active = [_Hypothesis(0.0, (), b"", None)]
    best = None
    forwards = checks = rejected = dead_ends = completed = 0
    peak = 1
    exhausted = False

    def ranking(score, tokens):
        return -score, tokens

    for _ in range(max_tokens):
        pending = []
        for hypothesis in active:
            if best is not None and hypothesis.score < best[0]:
                continue  # all future log probabilities <= 0
            if forwards == max_forwards:
                exhausted = True
                break
            forwards += 1
            candidates, cache = propose(hypothesis.tokens, hypothesis.cache, candidate_limit)
            count = 0
            viable = False
            for token, score in candidates[:candidate_limit]:
                if not isfinite(score) or score > 0:
                    continue
                new_score = hypothesis.score + score
                tokens = (*hypothesis.tokens, token)
                checks += 1
                if token == eos:
                    plan = guide.finish(hypothesis.raw)
                    if plan:
                        viable = True
                        completed += 1
                        if best is None or ranking(new_score, tokens) < ranking(best[0], best[1]):
                            best = new_score, tokens, plan
                    else:
                        rejected += 1
                    continue
                if not base <= token < base + len(parts):
                    rejected += 1
                    continue
                raw = hypothesis.raw + parts[token - base]
                if not guide.accepts(raw):
                    rejected += 1
                    continue
                viable = True
                pending.append(_Hypothesis(new_score, tokens, raw, cache))
                count += 1
                if count >= branch_width:
                    break
            if not viable:
                dead_ends += 1
        if exhausted or not pending:
            break
        pending.sort(key=lambda hypothesis: ranking(hypothesis.score, hypothesis.tokens))
        active = pending[:beam_width]
        peak = max(peak, len(active))
    else:
        exhausted = bool(active and (best is None or active[0].score >= best[0]))
    return SearchResult(best[2] if best else "", SearchStats(
        forwards, checks, rejected, dead_ends, completed, peak, exhausted))


def search_plan(model, prompt, *, max_tokens=160, beam_width=3, max_forwards=384,
                branch_width=3, candidate_limit=128, dialect=1):
    """Use a native plan checkpoint and return plan text plus bounded-search stats."""
    import torch

    from .model import BASE, BOS, EOS, RESPONSE

    if not (1 <= beam_width <= 8 and 1 <= branch_width <= 8 and 1 <= max_forwards <= 1024
            and 1 <= candidate_limit <= 256):
        raise ValueError("Budget de recherche hors limites.")
    if model.plan_mode != PLAN_MODE:
        return SearchResult()
    tokenizer, decoder = model.tokenizer, model.model
    prompt, table = bind(prompt) if model.literal_mode == MODE else (prompt, {})
    try:
        prompt = plan_prompt(prompt)
    except ValueError:
        return SearchResult()
    if dialect == 2:
        from .plan_v2 import PlanConstraintV2
        guide = PlanConstraintV2(table)
    elif dialect == 1:
        guide = PlanConstraint(table)
    else:
        raise ValueError("Dialecte de plan inconnu.")
    max_tokens = max(1, min(int(max_tokens), decoder.cfg.context // 2, 256))
    cap = decoder.cfg.context - max_tokens - 2
    tokens = tokenizer.encode(prompt)
    if len(tokens) > cap:
        prefix = min(24, cap // 4)
        tokens = tokens[:prefix] + tokens[-(cap - prefix):]
    device = decoder.tokens.weight.device
    initial = [BOS, *tokens, RESPONSE]

    def propose(previous, cache, limit):
        ids = torch.tensor([[previous[-1]] if previous else initial], device=device)
        logits, next_cache = decoder(ids, cache, incremental=True)
        scores = logits[0, -1].float().log_softmax(dim=0)
        order = scores.argsort(descending=True, stable=True)[:limit]
        # Only neural top-n candidates are considered, including EOS if ranked.
        return list(zip(order.tolist(), scores[order].tolist())), next_cache

    with torch.inference_mode():
        return _search(guide, propose, _pieces(tokenizer), eos=EOS, base=BASE,
                       max_tokens=max_tokens, beam_width=beam_width, max_forwards=max_forwards,
                       branch_width=branch_width, candidate_limit=candidate_limit)
