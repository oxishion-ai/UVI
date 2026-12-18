"""uvi_assistant.py -- coeur "assistant IDE" de Shion, sans interface graphique.

Objectif (lot Piko, issue #1, branche uvi/v7-dev) : donner a l'assistant integre a l'IDE UVI la capacite
de LIRE le code de l'editeur et de PROPOSER des modifications, sans jamais
ecrire directement dans le tampon de l'utilisateur.

Le contrat de securite est volontairement simple et testable :

1. Le modele repond en texte (eventuellement avec un bloc ```uvi ... ```).
2. A l'ENVOI de la demande, l'IDE capture un `DocumentSnapshot`
   (identite du document + texte + empreinte SHA-256). La reponse du
   modele est liee a cette capture, jamais au tampon actif a l'arrivee
   de la reponse : `make_proposal_from_snapshot` en fait une
   `EditProposal` (base capturee, texte propose, diff unifie complet).
3. L'IDE affiche le diff COMPLET (zone defilante, jamais tronque) et
   demande confirmation. Rien n'est applique sans `approved=True`
   explicite (`apply_proposal` leve sinon).
4. Avant l'apercu comme avant l'application, `verify_proposal_current`
   exige la meme identite de document ET la meme empreinte qu'a
   l'envoi. Modifier pendant l'attente, ou basculer vers un autre
   document -- meme au contenu identique -- refuse la proposition
   plutot que d'ecraser du travail ou le mauvais fichier.

Ce module ne depend ni de Tkinter ni du modele : l'IDE de bureau
(uvi_core.py), l'app mobile et les tests partagent exactement la meme
logique. La validation syntaxique UVI est injectable (`validator`) pour
eviter un import circulaire avec uvi_engine ; `validate_uvi_syntax`
fournit l'implementation par defaut via le vrai parseur, en import
paresseux.
"""
from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

_CODE_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_code_blocks(response: str) -> List[Tuple[str, str]]:
    """Retourne [(langage, code), ...] pour chaque bloc Markdown ```."""
    return [(lang.lower(), code.rstrip("\n")) for lang, code in _CODE_BLOCK_RE.findall(response or "")]


def extract_proposed_code(response: str) -> Optional[str]:
    """Extrait le code propose par le modele, ou None s'il n'y en a pas.

    Preference : premier bloc etiquete `uvi`, sinon premier bloc sans
    etiquette, sinon premier bloc tout court. Une reponse sans bloc de
    code est une reponse de discussion, pas une proposition d'edition --
    on ne devine jamais du code dans de la prose."""
    blocks = extract_code_blocks(response)
    if not blocks:
        return None
    for wanted in ("uvi", ""):
        for lang, code in blocks:
            if lang == wanted and code.strip():
                return code
    for _lang, code in blocks:
        if code.strip():
            return code
    return None


@dataclass(frozen=True)
class DocumentSnapshot:
    """Capture du document a l'envoi d'une demande au modele.

    `document_id` identifie le DOCUMENT (pas son contenu ni son nom) :
    deux tampons au contenu identique ont des identites differentes,
    et rouvrir le meme fichier en cree une nouvelle. C'est ce qui
    permet de refuser une proposition arrivee apres un changement de
    document, la ou une simple empreinte de contenu laisserait passer."""
    document_id: str
    filename: str
    text: str
    sha256: str


def capture_document(document_id: str, filename: str, text: str) -> DocumentSnapshot:
    """Fige identite + contenu + empreinte, a appeler a l'envoi."""
    text = text or ""
    return DocumentSnapshot(document_id=document_id,
                            filename=filename or "main.uvi",
                            text=text, sha256=_sha256(text))


@dataclass(frozen=True)
class EditProposal:
    filename: str
    base_text: str
    proposed_text: str
    base_sha256: str
    # Identite du document capture a l'envoi ; None seulement pour les
    # propositions construites hors capture (anciens appels/tests).
    document_id: Optional[str] = None

    @property
    def is_noop(self) -> bool:
        return self.base_text == self.proposed_text

    @property
    def diff(self) -> str:
        """Diff unifie base -> propose, pret a afficher pour relecture.

        Jamais vide pour une proposition non triviale, et jamais
        incomplet : `splitlines()` rend invisible une difference de
        saut de ligne final (base sans \\n final, propose avec, ou
        l'inverse), y compris quand un vrai changement de code existe
        a cote. On l'annonce donc explicitement dans les deux cas,
        sinon l'utilisateur confirmerait un apercu qui ne montre pas
        tout ce que l'application modifie dans le tampon."""
        diff = "\n".join(difflib.unified_diff(
            self.base_text.splitlines(),
            self.proposed_text.splitlines(),
            fromfile=self.filename + " (actuel)",
            tofile=self.filename + " (proposition Shion)",
            lineterm="",
        ))
        base_nl = self.base_text.endswith("\n")
        propose_nl = self.proposed_text.endswith("\n")
        if base_nl == propose_nl:
            return diff
        marqueur = ("+ (saut de ligne final ajoute)" if propose_nl
                    else "- (saut de ligne final retire)")
        if diff:
            return diff + "\n" + marqueur
        return "\n".join([
            "--- " + self.filename + " (actuel)",
            "+++ " + self.filename + " (proposition Shion)",
            marqueur,
        ])

    @property
    def changed_lines(self) -> int:
        return sum(1 for line in self.diff.splitlines()
                   if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))


class StaleProposalError(ValueError):
    """La base a change depuis la proposition : appliquer ecraserait du travail."""


def make_proposal(filename: str, current_text: str, model_response: str,
                  document_id: Optional[str] = None) -> Optional[EditProposal]:
    """Construit une proposition depuis une reponse du modele.

    Retourne None si la reponse ne contient pas de bloc de code, ou si le
    code propose est identique au texte de base (rien a appliquer) --
    y compris quand la seule difference est le saut de ligne final que
    la normalisation ci-dessous ajoute : ce n'est pas une edition du
    modele, et demander confirmation sur un diff vide pendant que
    l'application ajoute ce \\n violerait le contrat d'apercu.
    `current_text` doit etre le texte capture a l'envoi, pas le tampon
    actif a l'arrivee de la reponse -- preferer
    `make_proposal_from_snapshot`, qui rend cette confusion impossible."""
    proposed = extract_proposed_code(model_response)
    if proposed is None:
        return None
    if not proposed.endswith("\n"):
        proposed += "\n"
    base = current_text or ""
    if proposed == base or proposed == base + "\n":
        return None
    return EditProposal(filename=filename or "main.uvi", base_text=base,
                        proposed_text=proposed, base_sha256=_sha256(base),
                        document_id=document_id)


def make_proposal_from_snapshot(snapshot: DocumentSnapshot,
                                model_response: str) -> Optional[EditProposal]:
    """Proposition liee a la capture faite a l'envoi de la demande."""
    return make_proposal(snapshot.filename, snapshot.text, model_response,
                         document_id=snapshot.document_id)


def verify_proposal_current(proposal: EditProposal,
                            document_id: Optional[str],
                            current_text: str) -> None:
    """Leve StaleProposalError si le document actif n'est plus celui
    capture a l'envoi, ou si son contenu a change depuis. A appeler
    avant l'apercu ET avant l'application. Une proposition liee a un
    document exige cette identite exacte : l'absence d'identite, ou un
    autre document au contenu identique, est refusee aussi."""
    if proposal.document_id is not None and document_id != proposal.document_id:
        raise StaleProposalError(
            "Le document actif n'est plus celui vise par la demande "
            "Shion ; demandez une nouvelle proposition avant d'appliquer.")
    if _sha256(current_text or "") != proposal.base_sha256:
        raise StaleProposalError(
            "Le code a change depuis l'envoi de la demande Shion ; "
            "demandez une nouvelle proposition avant d'appliquer.")


def proposal_preview_text(proposal: EditProposal) -> str:
    """Texte d'apercu : le diff COMPLET, jamais tronque.

    Appliquer ce que l'utilisateur n'a pas pu voir est interdit : l'IDE
    affiche ce texte dans une zone defilante, quelle que soit sa
    taille, plutot que de couper le diff a N caracteres."""
    return (proposal.diff
            + "\n\nAppliquer ? (Ctrl+Z pour annuler)")


def apply_proposal(proposal: EditProposal, current_text: str, *, approved: bool,
                   document_id: Optional[str] = None) -> str:
    """Retourne le nouveau texte du tampon, ou leve.

    `approved` doit etre True : c'est la confirmation explicite de
    l'utilisateur apres lecture du diff. Aucun chemin de code ne doit
    appeler ceci avec approved=True automatiquement."""
    if not approved:
        raise PermissionError("Proposition Shion non approuvee : application refusee.")
    verify_proposal_current(proposal, document_id, current_text)
    return proposal.proposed_text


def validate_uvi_syntax(code: str) -> Tuple[bool, str]:
    """Valide du code UVI sans l'executer. Retourne (ok, message).

    Sur uvi/v7-dev, `shion.assistant.inspect_uvi` est la revue
    parser-grounded de reference (UnknownNode = issue) : on la reutilise
    plutot que de re-parser differemment. Repli : parseur direct."""
    try:
        from shion.assistant import inspect_uvi
        review = inspect_uvi(code or "")
        if review.issues:
            return False, "; ".join(review.issues)
        return True, ""
    except Exception:
        pass
    try:
        import uvi_engine as engine
        parser = engine.UVIParser(engine.UVILexer())
        nodes = parser.parse_program((code or "").splitlines())
        for node in nodes or []:
            if type(node).__name__ == "UnknownNode":
                return False, "instruction non reconnue: %r" % getattr(node, "raw", "")
        return True, ""
    except Exception as e:
        return False, str(e)


def editor_text(editor) -> str:
    """Texte actuel d'un widget Text (ou compatible), sans le \n final
    que Tk ajoute toujours (index end-1c)."""
    try:
        return editor.get("1.0", "end-1c")
    except Exception:
        return editor.get("1.0", "end").rstrip("\n")


def apply_to_editor(proposal: EditProposal, editor, *, approved: bool,
                    document_id: Optional[str] = None) -> str:
    """Applique une proposition approuvee dans l'editeur, en UNE unite
    d'annulation (undo) : autoseparators coupe pendant delete+insert,
    edit_separator avant/apres. Refuse sans approbation explicite et si
    le document a change depuis la proposition (base perimee)."""
    current = editor_text(editor)
    # apply_proposal leve PermissionError / StaleProposalError si besoin.
    new_text = apply_proposal(proposal, current, approved=approved,
                              document_id=document_id)
    config = getattr(editor, "config", None)
    previous = None
    if callable(config):
        try:
            previous = editor.cget("autoseparators")
            config(autoseparators=False)
        except Exception:
            previous = None
    try:
        if hasattr(editor, "edit_separator"):
            editor.edit_separator()
        editor.delete("1.0", "end")
        editor.insert("1.0", new_text)
        if hasattr(editor, "edit_separator"):
            editor.edit_separator()
    finally:
        if previous is not None:
            try:
                config(autoseparators=previous)
            except Exception:
                pass
    return new_text


def build_editor_context(filename: str, code: str, *, selection: str = "",
                         diagnostics: str = "", max_chars: int = 6000) -> str:
    """Contexte 'lecture' envoye au modele : fichier, code, selection, erreurs.

    Tronque le code au centre (debut + fin conserves) plutot qu'a la fin
    seulement : pour un long script, la fin contient souvent le point
    d'entree que l'assistant doit voir."""
    code = code or ""
    if len(code) > max_chars:
        half = max_chars // 2
        code = code[:half] + "\n... (milieu tronque) ...\n" + code[-half:]
    parts = ["[Fichier ouvert dans l'IDE UVI : %s]" % (filename or "main.uvi"),
             "```uvi\n%s\n```" % code]
    if selection.strip():
        parts.append("[Selection de l'utilisateur]\n```uvi\n%s\n```" % selection.strip())
    if diagnostics.strip():
        parts.append("[Erreurs / sortie recente]\n%s" % diagnostics.strip())
    return "\n\n".join(parts)


# Type du validateur injectable (voir docstring du module).
Validator = Callable[[str], Tuple[bool, str]]
