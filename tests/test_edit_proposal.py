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


# 5. Capture a l'envoi, pas a l'arrivee de la reponse (revue PR #2) ---------

def test_edit_during_wait_is_refused():
    # Capture a l'envoi de la demande...
    editor = FakeEditor(BASE)
    capture = A.capture_document("doc-1", "main.uvi", A.editor_text(editor))
    # ...l'utilisateur modifie pendant que le modele repond...
    editor._text = "@UVI\nx = 99\n! x\n"
    # ...la proposition reste basee sur la capture, pas sur le tampon actif.
    proposal = A.make_proposal_from_snapshot(capture, RESPONSE)
    assert proposal is not None
    assert proposal.document_id == "doc-1"
    assert "x = 1" in proposal.base_text and "x = 99" not in proposal.base_text
    # Refusee des la verification (avant apercu) et a l'application.
    with pytest.raises(A.StaleProposalError):
        A.verify_proposal_current(proposal, "doc-1", A.editor_text(editor))
    with pytest.raises(A.StaleProposalError):
        A.apply_to_editor(proposal, editor, approved=True,
                          document_id="doc-1")
    assert "x = 99" in A.editor_text(editor)  # travail preserve


def test_switch_to_identical_content_document_is_refused():
    editor = FakeEditor(BASE)
    capture = A.capture_document("doc-1", "main.uvi", A.editor_text(editor))
    proposal = A.make_proposal_from_snapshot(capture, RESPONSE)
    assert proposal is not None
    # Autre document, contenu strictement identique : l'empreinte seule
    # laisserait passer, l'identite doit refuser.
    autre = FakeEditor(BASE)
    assert A.editor_text(autre) == A.editor_text(editor)
    with pytest.raises(A.StaleProposalError):
        A.verify_proposal_current(proposal, "doc-2", A.editor_text(autre))
    with pytest.raises(A.StaleProposalError):
        A.apply_to_editor(proposal, autre, approved=True,
                          document_id="doc-2")
    # Et sans identite fournie, une proposition liee est refusee aussi.
    with pytest.raises(A.StaleProposalError):
        A.apply_to_editor(proposal, autre, approved=True)
    assert A.editor_text(autre) == BASE.rstrip("\n")


def test_same_document_unchanged_still_applies():
    editor = FakeEditor(BASE)
    capture = A.capture_document("doc-1", "main.uvi", A.editor_text(editor))
    proposal = A.make_proposal_from_snapshot(capture, RESPONSE)
    A.verify_proposal_current(proposal, "doc-1", A.editor_text(editor))
    A.apply_to_editor(proposal, editor, approved=True, document_id="doc-1")
    assert "x = 2" in A.editor_text(editor)


# 6. Apercu complet, jamais tronque (revue PR #2) -----------------------------

def test_large_diff_preview_is_complete_including_tail_change():
    # Grand fichier : la modification importante est a la toute fin,
    # bien au-dela des 4 000 caracteres de l'ancien apercu tronque.
    lignes = ["@UVI"] + ["v%d = %d" % (i, i) for i in range(400)]
    base = "\n".join(lignes + ["resultat = 1", "! resultat"]) + "\n"
    # Chaque ligne change : le diff depasse largement 4 000 caracteres
    # et le changement important final arrive tout a la fin du diff.
    propose_lignes = ["@UVI"] + ["v%d = %d" % (i, i + 1000)
                                 for i in range(400)]
    propose = "\n".join(
        propose_lignes + ["resultat = 424242", "! resultat"]) + "\n"
    proposal = A.make_proposal(
        "main.uvi", base, "```uvi\n%s```" % propose, document_id="doc-1")
    assert proposal is not None
    assert len(proposal.diff) > 4000
    apercu = A.proposal_preview_text(proposal)
    # Le diff entier est present, y compris le changement final.
    assert proposal.diff in apercu
    assert "-resultat = 1" in apercu
    assert "+resultat = 424242" in apercu
    assert "tronque" not in apercu


# 7. Saut de ligne final invisible (revue PR #2, Ylan) -----------------------
# La normalisation ajoute un \n final au code propose ; si la base n'en
# a pas et que le code est par ailleurs identique, splitlines() donnait
# un diff VIDE alors que l'application ajoutait ce \n : confirmation
# demandee sur un apercu vide. Semantique retenue : ce n'est pas une
# edition du modele, donc pas de proposition ; et un EditProposal
# construit directement affiche quand meme la difference explicitement.

def test_identical_code_without_final_newline_means_no_proposal():
    base_sans_nl = BASE.rstrip("\n")
    assert A.make_proposal(
        "main.uvi", base_sans_nl,
        "```uvi\n@UVI\nx = 1\n! x\n```") is None
    capture = A.capture_document("doc-1", "main.uvi", base_sans_nl)
    assert A.make_proposal_from_snapshot(
        capture, "```uvi\n@UVI\nx = 1\n! x\n```") is None


def test_real_change_without_final_newline_still_proposed():
    proposal = A.make_proposal(
        "main.uvi", BASE.rstrip("\n"), RESPONSE)
    assert proposal is not None
    assert "-x = 1" in proposal.diff
    assert "+x = 2" in proposal.diff


def test_trailing_newline_only_diff_is_explicit_never_empty():
    ajoute = A.EditProposal(
        filename="main.uvi", base_text=BASE.rstrip("\n"),
        proposed_text=BASE, base_sha256=A._sha256(BASE.rstrip("\n")))
    assert not ajoute.is_noop
    assert "saut de ligne final ajoute" in ajoute.diff
    assert ajoute.changed_lines == 1
    assert "saut de ligne final ajoute" in A.proposal_preview_text(ajoute)

    retire = A.EditProposal(
        filename="main.uvi", base_text=BASE,
        proposed_text=BASE.rstrip("\n"), base_sha256=A._sha256(BASE))
    assert "saut de ligne final retire" in retire.diff
    assert retire.changed_lines == 1


# 8. Cas mixte (revue PR #2, Ylan, review 6410020337) ----------------------
# Changement de code reel + difference de saut de ligne final : le diff
# de code existait, donc l'ancien code ignorait le marqueur et l'apercu
# n'annoncait pas le saut final ajoute/retire par l'application.

def test_mixed_code_change_and_final_newline_added_is_announced():
    base_sans_nl = BASE.rstrip("\n")
    proposal = A.make_proposal("main.uvi", base_sans_nl, RESPONSE)
    assert proposal is not None
    assert "-x = 1" in proposal.diff
    assert "+x = 2" in proposal.diff
    assert "+ (saut de ligne final ajoute)" in proposal.diff
    assert "+ (saut de ligne final ajoute)" in A.proposal_preview_text(proposal)
    # 2 lignes de code + le saut final compte comme changement.
    assert proposal.changed_lines == 3
    applique = A.apply_proposal(proposal, base_sans_nl, approved=True)
    assert applique == proposal.proposed_text
    assert applique.endswith("\n") and not base_sans_nl.endswith("\n")


def test_mixed_code_change_and_final_newline_removed_is_announced():
    propose_sans_nl = BASE.replace("x = 1", "x = 2").rstrip("\n")
    proposal = A.EditProposal(
        filename="main.uvi", base_text=BASE,
        proposed_text=propose_sans_nl, base_sha256=A._sha256(BASE))
    assert "-x = 1" in proposal.diff
    assert "+x = 2" in proposal.diff
    assert "- (saut de ligne final retire)" in proposal.diff
    assert "- (saut de ligne final retire)" in A.proposal_preview_text(proposal)
    assert proposal.changed_lines == 3
    applique = A.apply_proposal(proposal, BASE, approved=True)
    assert applique == propose_sans_nl
    assert not applique.endswith("\n") and BASE.endswith("\n")


def test_code_change_without_final_newline_difference_unchanged():
    # Meme presence de saut final des deux cotes : aucun marqueur,
    # diff et compteur exactement comme avant le correctif.
    for base, propose in ((BASE, BASE.replace("x = 1", "x = 2")),
                          (BASE.rstrip("\n"),
                           BASE.replace("x = 1", "x = 2").rstrip("\n"))):
        proposal = A.EditProposal(
            filename="main.uvi", base_text=base, proposed_text=propose,
            base_sha256=A._sha256(base))
        assert "saut de ligne final" not in proposal.diff
        assert proposal.changed_lines == 2
