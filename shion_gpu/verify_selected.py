"""Private prototype of the explicit 'Vérifier ce script' action.
No prompt guessing, no automatic invocation by the chat model, no editor changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from shion_native.sandbox import run_isolated
from shion_native.data import _safe,parse_source
from uvi_engine import BytecodeError,UVISyntaxError


@dataclass(frozen=True)
class Verification:
    status: str
    outputs: tuple[str, ...] = ()
    code: str | None = None
    line: int | None = None
    column: int | None = None


def verify_selected(sources):
    """Check at most one explicitly selected buffer on the existing isolated VM."""
    if isinstance(sources,str):
        raise TypeError("Provide the list of selected buffers")
    buffers=tuple(islice(iter(sources),2))
    if not buffers:return Verification("missing")
    if len(buffers)!=1:return Verification("ambiguous")
    source=buffers[0]
    if not isinstance(source,str) or len(source)>2500:return Verification("budget")
    source=source.replace("\r\n","\n")
    if not source.startswith("@UVI\n"):return Verification("header")
    try:
        nodes=parse_source(source)
    except UVISyntaxError as exc:
        d=exc.diagnostic.to_dict()
        return Verification("syntax",code=str(d.get("code","SYNTAX_ERROR")),
                            line=exc.line,column=exc.column)
    except (ValueError,SyntaxError,BytecodeError,RecursionError,OverflowError):
        return Verification("syntax",code="SYNTAX_ERROR")
    if not _safe(nodes):return Verification("capability_refused")
    try:
        result=run_isolated(source)
    except ValueError:
        return Verification("unavailable")
    if len(result.output)>12 or sum(len(s) for s in result.output)>800:
        return Verification("trace_budget")
    output=tuple(result.output)
    if result.trapped is not None:return Verification("runtime",output,str(result.trapped))
    return Verification("verified",output)


def render(result):
    s=result.status
    if s=="verified":return "\n".join(result.outputs) if result.outputs else "Aucun affichage."
    if s=="runtime":
        message=f"La VM s’est arrêtée : {result.code}."
        if result.outputs:message+="\nAffichages avant l’arrêt :\n"+"\n".join(result.outputs)
        return message
    if s=="syntax":
        where=f", ligne {result.line}" if type(result.line) is int else ""
        if type(result.column) is int:where+=f", colonne {result.column}"
        return f"Syntaxe refusée ({result.code}{where}). Script non exécuté."
    return {
        "missing":"Je n’ai pas de script sélectionné.",
        "ambiguous":"Sélectionne le script à vérifier.",
        "budget":"Le script dépasse les limites de vérification.",
        "header":"L’en-tête @UVI est requis. Script non exécuté.",
        "capability_refused":"Le script utilise une capacité indisponible dans le bac de vérification. Il n’a pas été exécuté.",
        "unavailable":"La vérification isolée n’a pas pu aboutir.",
        "trace_budget":"La sortie dépasse la limite d’affichage de la vérification.",
    }[s]
