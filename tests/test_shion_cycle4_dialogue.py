from shion_native.cycle4_dialogue import external_rows, ground, training_rows, with_evidence
from shion_native.data import evaluate, make_prompt


def test_cycle4_gold_and_disjoint():
    train, external = training_rows(), external_rows()
    assert len(train) >= 50 and len(external) == 6
    assert {r["prompt"] for r in train}.isdisjoint(r["prompt"] for r in external)
    assert sum(r["evidence"] is not None for r in external) == 5
    gold = {r["prompt"]: r["answer"] for r in external}
    assert evaluate(external, gold.__getitem__)["chat"]["passed"] == len(external)


def test_current_unchanged_program_and_docs():
    q = make_prompt("chat", "Quelle est la dernière sortie ?\n```uvi\n@UVI\n! 19\n```")
    assert 'sorties exactes ["19"]' in ground(q)
    assert with_evidence(q).endswith("\nShion :")
    assert "docs/PORTS_TEXTE.md" in ground(make_prompt("chat", "IO.READ utilise quel port ?"))


def test_no_host_or_stale_code_is_run(monkeypatch):
    def no_run(_source):
        raise AssertionError("L'interpréteur ne doit pas être appelé.")
    monkeypatch.setattr("shion_native.cycle4_dialogue.run_isolated", no_run)
    q = make_prompt("chat", "Inspecte ceci.\n```uvi\n@UVI\nIO.READ \"note\" -> texte\n```")
    assert "hors du sous-ensemble sans capacités" in ground(q)
    older = (("user", "```uvi\n@UVI\n! 999\n```"), ("assistant", "J’ai lu le brouillon."))
    assert ground(make_prompt("chat", "Un autre brouillon est prêt.", older)) is None
