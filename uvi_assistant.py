"""uvi_assistant.py -- coeur "assistant IDE" de Shion, sans interface graphique.

Objectif (lot Piko, issue #1, branche uvi/v7-dev) : donner a l'assistant integre a l'IDE UVI la capacite
de LIRE le code de l'editeur et de PROPOSER des modifications, sans jamais
ecrire directement dans le tampon de l'utilisateur.

Le contrat de securite est volontairement simple et testable :

1. Le modele repond en texte (eventuellement avec un bloc ```uvi ... ```).
2. `make_proposal` transforme cette reponse en `EditProposal` : texte
   actuel (base), texte propose, empreinte SHA-256 de la base, et diff
   unifie lisible par un humain.
3. L'IDE affiche le diff et demande confirmation. Rien n'est applique
   sans `approved=True` explicite (`apply_proposal` leve sinon).
4. Si l'utilisateur a modifie le tampon entre la proposition et
   l'approbation, l'empreinte ne correspond plus et l'application est
   refusee (base perimee) plutot que d'ecraser son travail.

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
class EditProposal:
    filename: str
    base_text: str
    proposed_text: str
    base_sha256: str

    @property
    def is_noop(self) -> bool:
        return self.base_text == self.proposed_text

    @property
    def diff(self) -> str:
        """Diff unifie base -> propose, pret a afficher pour relecture."""
        return "\n".join(difflib.unified_diff(
            self.base_text.splitlines(),
            self.proposed_text.splitlines(),
            fromfile=self.filename + " (actuel)",
            tofile=self.filename + " (proposition Shion)",
            lineterm="",
        ))

    @property
    def changed_lines(self) -> int:
        return sum(1 for line in self.diff.splitlines()
                   if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))


class StaleProposalError(ValueError):
    """La base a change depuis la proposition : appliquer ecraserait du travail."""


def make_proposal(filename: str, current_text: str, model_response: str) -> Optional[EditProposal]:
    """Construit une proposition depuis une reponse du modele.

    Retourne None si la reponse ne contient pas de bloc de code, ou si le
    code propose est identique au texte actuel (rien a appliquer)."""
    proposed = extract_proposed_code(model_response)
    if proposed is None:
        return None
    if not proposed.endswith("\n"):
        proposed += "\n"
    base = current_text or ""
    if proposed == base:
        return None
    return EditProposal(filename=filename or "main.uvi", base_text=base,
                        proposed_text=proposed, base_sha256=_sha256(base))


def apply_proposal(proposal: EditProposal, current_text: str, *, approved: bool) -> str:
    """Retourne le nouveau texte du tampon, ou leve.

    `approved` doit etre True : c'est la confirmation explicite de
    l'utilisateur apres lecture du diff. Aucun chemin de code ne doit
    appeler ceci avec approved=True automatiquement."""
    if not approved:
        raise PermissionError("Proposition Shion non approuvee : application refusee.")
    if _sha256(current_text or "") != proposal.base_sha256:
        raise StaleProposalError(
            "Le code a change depuis la proposition Shion ; "
            "demandez une nouvelle proposition avant d'appliquer.")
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


def apply_to_editor(proposal: EditProposal, editor, *, approved: bool) -> str:
    """Applique une proposition approuvee dans l'editeur, en UNE unite
    d'annulation (undo) : autoseparators coupe pendant delete+insert,
    edit_separator avant/apres. Refuse sans approbation explicite et si
    le document a change depuis la proposition (base perimee)."""
    current = editor_text(editor)
    # apply_proposal leve PermissionError / StaleProposalError si besoin.
    new_text = apply_proposal(proposal, current, approved=approved)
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
