from shion_native.constrained import PlanConstraint
from shion_native.plan_search import _search


def _run(next_tokens, *, budget=30, beam=2, branches=2):
    pieces = (b"IF 1\n", b"OUT 4", b"OUT 5", b"END\n", b"@admin")
    return _search(
        PlanConstraint(), lambda tokens, cache, limit: (next_tokens.get(tokens, []), None),
        pieces, eos=3, base=4, max_tokens=8, beam_width=beam, max_forwards=budget,
        branch_width=branches, candidate_limit=8,
    )


def test_search_recovers_from_better_but_dead_prefix():
    next_tokens = {(): [(4,-0.1),(5,-1.0)], (4,): [(7,-0.2),(3,-1.0)],
                   (5,): [(3,-0.1)]}
    result = _run(next_tokens)
    assert result.plan == "OUT 4"
    assert result.stats.dead_ends == 1
    assert result.stats.completed == 1
    assert result.stats.rejected == 2
    assert result.stats.peak_beam == 2
    assert not _run(next_tokens, beam=1).plan


def test_search_budget_never_fabricates_termination_and_ties_are_stable():
    choices = {(): [(6,-0.5),(5,-0.5)], (5,): [(3,-0.1)], (6,): [(3,-0.1)]}
    assert _run(choices).plan == "OUT 4"
    result = _run(choices,budget=1)
    assert result.plan == ""
    assert result.stats.forwards == 1
    assert result.stats.budget_exhausted


def test_capability_is_rejected_even_with_highest_neural_score():
    result = _run({(): [(8,-0.1),(5,-0.5)], (5,): [(3,-0.1)]})
    assert result.plan == "OUT 4"
    assert result.stats.rejected == 1
