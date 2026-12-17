"""Lot Piko (issue #1) : proposition d'edition de l'assistant dans
l'editeur -- apercu (diff), confirmation humaine obligatoire, refus si
le document a change, annulation (undo) en une unite.

Contrat model-independent : ces tests ne branchent aucun modele, juste
des reponses texte simulees, comme le ferait Shion ou tout autre backend.
"""
import pytest

import uvi_assistant as A

BASE = "@UVI\nx = 1\n! x\n"
RESPONSE = "Voici la correction :\n```uvi\n@UVI\nx = 2\n! x\n```"


class FakeEditor:
    """Widget Text minimal : get/delete/insert + undo par separateurs,
    comme Tk avec autoseparators coupe pendant l'application."""

    def __init__(self, text):
        self._text = text
        self._undo_stack = []
        self._unit_start = None
        self.autoseparators = True

    def get(self, start, end):
        assert start == "1.0"
        return self._text[:-1] if end == "end-1c" and self._text.endswith("\n") \
            else self._text

    def delete(self, start, end):
        self._text = ""

    def insert(self, index, text):
        self._text += text

    def edit_separator(self):
        if self._unit_start is None:
            self._unit_start = self._text
        else:
            if self._unit_start != self._text:
                self._undo_stack.append(self._unit_start)
            self._unit_start = None

    def edit_undo(self):
        self._text = self._undo_stack.pop()

    def cget(self, option):
        assert option == "autoseparators"
        return self.autoseparators

    def config(self, **kwargs):
        if "autoseparators" in kwargs:
            self.autoseparators = kwargs["autoseparators"]


def _proposal(base=BASE, response=RESPONSE):
    proposal = A.make_proposal("main.uvi", base, response)
    assert proposal is not None
    return proposal


# 1. Apercu : diff lisible avant toute ecriture ----------------------------

def test_preview_diff_shows_change_without_writing():
    editor = FakeEditor(BASE)
    proposal = _proposal()
    assert "-x = 1" in proposal.diff
    assert "+x = 2" in proposal.diff
    assert proposal.changed_lines == 2
    assert not proposal.is_noop
    # Rien n'a ete ecrit dans l'editeur par la seule proposition.
    assert A.editor_text(editor) == BASE.rstrip("\n")


def test_no_code_block_or_identical_code_means_no_proposal():
    assert A.make_proposal("main.uvi", BASE, "Bonne question !") is None
    assert A.make_proposal(
        "main.uvi", BASE, "```uvi\n@UVI\nx = 1\n! x\n```") is None


def test_proposed_code_validated_by_v7_parser_review():
    ok, _ = A.validate_uvi_syntax("@UVI\nx = 2\n! x\n")
    assert ok
    ok, message = A.validate_uvi_syntax("@UVI\n@SYNTAX INDENT\n~ 1 ->\n")
    assert not ok and message


# 2. Confirmation humaine obligatoire ---------------------------------------

def test_apply_without_human_confirmation_is_refused():
    editor = FakeEditor(BASE)
    proposal = _proposal(base=A.editor_text(editor))
    with pytest.raises(PermissionError):
        A.apply_to_editor(proposal, editor, approved=False)
    assert A.editor_text(editor) == BASE.rstrip("\n")
    with pytest.raises(PermissionError):
        A.apply_proposal(proposal, A.editor_text(editor), approved=False)


def test_apply_with_confirmation_writes_proposed_text():
    editor = FakeEditor(BASE)
    proposal = _proposal(base=A.editor_text(editor))
    new_text = A.apply_to_editor(proposal, editor, approved=True)
    assert "x = 2" in new_text
    assert "x = 2" in A.editor_text(editor)


# 3. Refus si le document a change -------------------------------------------

def test_stale_document_is_refused_and_preserved():
    editor = FakeEditor(BASE)
    proposal = _proposal(base=A.editor_text(editor))
    # L'utilisateur continue de taper apres la proposition.
    editor._text = "@UVI\nx = 99\n! x\n"
    with pytest.raises(A.StaleProposalError):
        A.apply_to_editor(proposal, editor, approved=True)
    assert "x = 99" in A.editor_text(editor)


# 4. Undo : une seule unite d'annulation --------------------------------------

def test_apply_is_one_undo_unit():
    editor = FakeEditor(BASE)
    proposal = _proposal(base=A.editor_text(editor))
    A.apply_to_editor(proposal, editor, approved=True)
    assert "x = 2" in A.editor_text(editor)
    assert editor.autoseparators is True  # reglage restaure
    editor.edit_undo()
    assert A.editor_text(editor) == BASE.rstrip("\n")
    assert editor._undo_stack == []  # une seule unite, pas deux


def test_editor_context_read_side():
    ctx = A.build_editor_context("jeu.uvi", BASE, selection="! x",
                                 diagnostics="[ERREUR] test", max_chars=1000)
    assert "jeu.uvi" in ctx and "[Selection" in ctx and "[Erreurs" in ctx
