"""Staged C7 candidate admission: parser first, then a capped isolated VM.

Admitted beams are still ranked by C6's neural probability. A trap-free run
is not evidence that the program solves the user's requested task.
"""
from dataclasses import dataclass

from shion_native.constrained import _pieces
from shion_native.literals import MODE, bind
from shion_native.plan import PLAN_MODE, plan_prompt
from shion_native.plan_search import SearchStats, _search
from shion_native.plan_v2 import PlanConstraintV2, lower_plan_v2
from shion_native.sandbox import run_isolated


@dataclass(frozen=True)
class AdmissionStats:
    executed: int = 0
    admitted: int = 0
    trapped: int = 0
    refused: int = 0
    cache_hits: int = 0
    budget_refused: int = 0


@dataclass(frozen=True)
class AdmissionResult:
    plan: str = ""
    stats: SearchStats = SearchStats()
    admission: AdmissionStats = AdmissionStats()


class AdmittingConstraint(PlanConstraintV2):
    def __init__(self, table=None, *, max_executions=4):
        if type(max_executions) is not int or not 1 <= max_executions <= 8:
            raise ValueError("Nombre d'essais VM attendu : 1 à 8.")
        super().__init__(table)
        self.max_executions = max_executions
        self._seen = {}
        self._counts = {k: 0 for k in AdmissionStats.__dataclass_fields__}

    @property
    def stats(self):
        return AdmissionStats(**self._counts)

    def finish(self, raw):
        plan = super().finish(raw)
        if not plan:
            return ""
        # Deduplicate the actual UVI code, including equivalent plan spellings.
        source = lower_plan_v2(plan)
        if source in self._seen:
            self._counts["cache_hits"] += 1
            return plan if self._seen[source] else ""
        if self._counts["executed"] >= self.max_executions:
            self._counts["budget_refused"] += 1
            return ""
        self._counts["executed"] += 1  # consume before starting; no retries
        try:
            result = run_isolated(source)
            trap = result.trapped
        except (ValueError, OSError, AttributeError):
            self._counts["refused"] += 1
            self._seen[source] = False
            return ""
        accepted = trap is None
        self._seen[source] = accepted
        self._counts["admitted" if accepted else "trapped"] += 1
        return plan if accepted else ""


def search_admitted_plan(model, prompt, *, max_executions=4, max_tokens=160,
                         beam_width=3, max_forwards=384, branch_width=3,
                         candidate_limit=128, prepare_plan=None):
    """Expand v2 plan prefixes; run only completed parser-allowed candidates."""
    import torch

    from shion_native.model import BASE, BOS, EOS, RESPONSE

    if not (1 <= beam_width <= 8 and 1 <= branch_width <= 8 and 1 <= max_forwards <= 1024
            and 1 <= candidate_limit <= 256):
        raise ValueError("Budget de recherche hors limites.")
    if model.plan_mode != PLAN_MODE:
        return AdmissionResult()
    tok, decoder = model.tokenizer, model.model
    if prepare_plan is None:
        prompt, table = bind(prompt) if model.literal_mode == MODE else (prompt, {})
        guide = AdmittingConstraint(table, max_executions=max_executions)
    else:
        prompt, guide = prepare_plan(prompt, max_executions, model.literal_mode == MODE)
    try:
        prompt = plan_prompt(prompt)
    except ValueError:
        return AdmissionResult()
    max_tokens = max(1, min(int(max_tokens), decoder.cfg.context // 2, 256))
    cap = decoder.cfg.context - max_tokens - 2
    tokens = tok.encode(prompt)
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
        return list(zip(order.tolist(), scores[order].tolist())), next_cache

    with torch.inference_mode():
        found = _search(guide, propose, _pieces(tok), eos=EOS, base=BASE, max_tokens=max_tokens,
                        beam_width=beam_width, max_forwards=max_forwards, branch_width=branch_width,
                        candidate_limit=candidate_limit)
    return AdmissionResult(found.plan, found.stats, guide.stats)
