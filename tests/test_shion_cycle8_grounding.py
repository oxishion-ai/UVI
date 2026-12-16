from shion_native.data import make_prompt

from shion_native import cycle8_grounding as mod


def _prompt(text, history=()):
    return make_prompt("chat", text, history)


def test_current_quote_round_trip_and_unknown_slot_fail_closed():
    g = mod.ground_prompt(_prompt("Mon carnet s’appelle « Vespre violet ». Quel est son nom ?",
                                  (("user", 'Ancien nom : "jamais"'), ("assistant", "Bien reçu."))))
    assert g.slots == (("FACTREF00", "Vespre violet"),)
    assert '"jamais"' in g.prompt and "« FACTREF00 »" in g.prompt
    answer = "Le carnet s’appelle Vespre violet."
    assert mod.restore_reply(mod.encode_target(answer, g), g) == answer
    assert mod.restore_reply("Il s’appelle FACTREF12.", g) is None


def test_vm_and_parser_offer_current_evidence_not_old_or_answer():
    current = 'Que calcule ce bloc ?\n```uvi\n@UVI\n! 634 + 28\n! "roselière"\n```'
    old = 'Voici une version précédente :\n```uvi\n@UVI\n! 7777\n```'
    g = mod.ground_prompt(_prompt(current, (("user",old),("assistant","D'accord."))))
    assert g.status == "verified"
    assert dict(g.slots) == {"FACTREF00":"662","FACTREF01":"roselière"}
    assert 'sorties_vm' in g.prompt and current in g.prompt
    broken = _prompt("Quel est le diagnostic ?\n```uvi\n@UVI\n% 2\n    ! 909\n```")
    g = mod.ground_prompt(broken)
    assert g.status == "diagnostic" and "BLOCK_HEADER_ARROW" in dict(g.slots).values()


def test_selection_and_capabilities_never_reach_vm(monkeypatch):
    def forbidden(*_):
        raise AssertionError("VM ne doit pas être appelée")
    monkeypatch.setattr(mod, "run_isolated", forbidden)
    block = '\n```uvi\n@UVI\n! 43\n```'
    ambiguous = _prompt("Et voici deux possibilités" + block + block)
    malformed = _prompt("Explique\n```uvi\n@UVI\n! 44")
    privileged = _prompt('Explique\n```uvi\n@UVI\nMODULE "hors.uvi" -> x\n```')
    for candidate,status in ((ambiguous,"ambiguous"),(malformed,"invalid-envelope-or-open-fence"),
                             (privileged,"syntax-only")):
        result = mod.ground_prompt(candidate)
        assert result.status == status
        assert not result.slots


def test_literal_codec_does_not_replace_subword_values():
    g = mod.ground_prompt(_prompt('Mémorise "12".'))
    assert mod.encode_target("312 et 12, puis 120.", g) == "312 et FACTREF00, puis 120."
