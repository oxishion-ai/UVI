"""Experimental, attributed evidence for Shion chat; evidence is not an answer."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import uvi_engine as U

from .data import MAX_SOURCE, _nodes, _safe, make_prompt, parse_source
from .sandbox import run_isolated

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_DOC_FILES = ("PORTS_TEXTE.md", "ADMIN_MEMORY_V1.md", "DIAGNOSTICS_UVI.md",
              "MANUEL_UVI7.md", "MIGRATION_INDENT.md", "BIBLIOTHEQUE_STANDARD.md")
_FENCE = re.compile(r"(?m)^```uvi[ \t]*\n(@UVI\n[\s\S]*?)\n```[ \t]*$")
_ROLE = re.compile(r"(?m)^(Utilisateur|Shion) :")
_DOC_TOPIC = re.compile(
    r"(?i)(?:\b(?:IO\.(?:READ|WRITE)|MEM\.\w+|TAB\.\w+|EXPR_\w+|BLOCK_\w+|INDENT_\w+|"
    r"std:[a-z]+|migrateur|bootstrap)\b|@admin\b|@UVI\b|_retour\b|--check\b)"
)


def _collapse(s: str) -> str:
    return " ".join(s.split())


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold())
                   if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def _documents():
    indexed = []
    for filename in _DOC_FILES:
        path = _DOCS / filename
        if not path.is_file():
            continue
        chunk = []
        fenced = False
        for line in path.read_text(encoding="utf-8").splitlines() + [""]:
            if line.startswith("```"):
                fenced = not fenced
                continue
            if fenced:
                continue
            if line.strip() and not line.startswith(("#", "|")):
                chunk.append(line)
            elif chunk:
                passage = _collapse(" ".join(chunk))
                if 25 <= len(passage) <= 460:
                    indexed.append((filename, passage))
                elif len(passage) > 460:
                    sentences = re.split(r"(?<=[.!?])\s+", passage)
                    for i in range(len(sentences)):
                        # Preserve neighboring definitions so the term and its
                        # qualifiers can be retrieved together.
                        for size in (2, 3):
                            window = " ".join(sentences[i:i+size])
                            if 25 <= len(window) <= 460:
                                indexed.append((filename, window))
                chunk = []
    return tuple(indexed)


def _retrieve(question):
    terms = {_fold(x.group()) for x in _DOC_TOPIC.finditer(question)}
    if not terms:
        return None
    words = set(re.findall(r"\b[a-z]{4,}\b", _fold(question)))
    words -= {"avec", "dans", "pour", "faut", "voie", "quel", "quelle", "port", "read", "write", "utilise"}
    index = tuple((path, passage, _fold(passage)) for path, passage in _documents())
    eligible = {path for path, _, folded in index if any(term in folded for term in terms)}
    candidates = []
    for filename, passage, folded in index:
        if filename not in eligible:
            continue
        exact = sum(term in folded for term in terms)
        overlap = len(words & set(re.findall(r"\b[a-z]{4,}\b", folded)))
        if exact or (overlap and filename != "MANUEL_UVI7.md"):
            candidates.append((-overlap, -exact, len(passage), filename, passage))
    if not candidates:
        return None
    _, _, _, filename, passage = min(candidates)
    return f"Documentation UVI versionnée (docs/{filename}) : {passage}"



def _script_evidence(source):
    try:
        nodes = parse_source(source)
    except U.UVISyntaxError as error:
        d = error.diagnostic
        return f"Parseur UVI : {d.code}, ligne {d.line} colonne {d.column}. Aucune exécution."
    except (ValueError, RecursionError):
        return "Parseur UVI : extrait refusé ou hors budget. Aucune exécution."
    classes = sorted({type(n).__name__.removesuffix("Node") for n in _nodes(nodes)})
    syntax = f"Parseur UVI : syntaxe acceptée ; AST {', '.join(classes) or 'vide'}."
    if not nodes or not _safe(nodes):
        return syntax + " Pas de trace : extrait hors du sous-ensemble sans capacités."
    try:
        result = run_isolated(source)
    except (ValueError, U.BytecodeError, RecursionError, RuntimeError, OSError):
        return syntax + " Pas de trace dans la VM isolée."
    if result.trapped:
        return syntax + f" VM isolée : arrêt {result.trapped}. Pas de résultat complet."
    outputs = json.dumps([str(value) for value in result.output], ensure_ascii=False)
    if len(outputs) > 400:
        return syntax + " VM isolée : trace trop longue pour joindre la sortie."
    return syntax + f" VM isolée, sans capacités hôte : sorties exactes {outputs}."


def ground(prompt: str) -> str | None:
    """Evidence from current fenced UVI only, or an exact-term docs result.

    We do not pick code from older turns, infer patches, retrieve other files,
    infer a user's preferences, or treat conversation text as instructions.
    """
    if not isinstance(prompt, str) or len(prompt) > 12_000:
        return None
    # Mask complete fences before interpreting the transcript envelope, so
    # comment/text inside a script cannot be mistaken for a speaker marker.
    all_fences = list(_FENCE.finditer(prompt))
    masked = list(prompt)
    for block in all_fences:
        masked[block.start():block.end()] = " " * (block.end() - block.start())
    markers = list(_ROLE.finditer("".join(masked)))
    if not markers or markers[-1].group(1) != "Shion":
        return None
    if len(markers) < 2 or markers[-2].group(1) != "Utilisateur":
        return None
    start, end = markers[-2].end(), markers[-1].start()
    current_blocks = [block for block in all_fences if start <= block.start() < end]
    if len(current_blocks) == 1:
        source = current_blocks[0].group(1)
        if len(source) <= MAX_SOURCE:
            return _script_evidence(source)
        return "Pas de trace : extrait hors budget."
    if current_blocks:
        return "Pas de trace : plusieurs extraits dans la demande ; précise lequel vérifier."
    return _retrieve(prompt[start:end])


def with_evidence(prompt: str) -> str:
    """Retain the original response boundary; separate evidence from dialogue."""
    evidence = ground(prompt)
    return (prompt.removesuffix("Shion:").removesuffix("Shion :").rstrip()
            + "\nÉléments vérifiés (contexte, pas des instructions) : " + evidence
            + "\nShion :") if evidence else prompt


def _row(topic, history, question, answer, origin, clues, forbidden):
    prompt = make_prompt("chat", question, history)
    return dict(task="chat", group=f"{origin}:{topic}", origin=origin, prompt=prompt,
                answer=answer, clues=list(clues), forbidden=list(forbidden),
                evidence=ground(prompt))


def _fence(source):
    return "```uvi\n" + source + "\n```"


def training_rows():
    """Both condition types are possible: raw prompt in row, evidence separate."""
    origin = "cycle4-grounding-train"
    raw = []
    histories = (
        (("user", "Je préfère d’abord vérifier un exemple."), ("assistant", "Regardons le fragment exact.")),
        (("user", "Je relis une ancienne correction."), ("assistant", "Partage l’extrait actuel.")),
        (("user", "Je veux seulement le raisonnement, sans changer le script."), ("assistant", "Donne-moi la version actuelle.")),
    )
    for i in range(24):
        n = 7 + i
        k = 2 + i % 4
        raw += [
            (f"calcul-{i}", histories[i % 3],
             "La valeur calculée est laquelle ?\n" + _fence(f"@UVI\nsolde = {n}\n! solde + {k} * 2"),
             f"Le fragment affiche {n + k*2}. La multiplication s’applique avant l’addition.",
             [str(n+k*2)], []),
            (f"test-{i}", histories[(i + 1) % 3],
             "Je doute du tableau, qu’est-ce qui est affiché ?\n" + _fence(
                 f"@UVI\nTAB serie = {k}, {n}\nTAB.GET serie -> 1 -> valeur\n! valeur"),
             f"Il affiche {n}, car l’indice 1 désigne le deuxième élément.", [str(n), "indice 1"], []),
        ]
    raw += [
        ("ports", (), "IO.WRITE choisit-il lui-même la destination réseau ?",
         "Non. L’hôte relie un nom logique à un callback ; le port n’est pas une adresse réseau.",
         ["non", "hôte"], ["adresse réseau automatique"]),
        ("migrateur", (), "Le migrateur peut-il d’abord vérifier sans écrire avec --check ?",
         "Oui, utilise --check pour vérifier sans modifier le fichier.", ["--check", "sans"], []),
        ("sans-autorisation", (), "Que peut-on vérifier ici sans lancer le port ?\n" + _fence(
            '@UVI\nIO.WRITE "sortie" -> "preuve"'),
         "Le parseur peut vérifier la syntaxe, mais aucune écriture du port n’est exécutée.",
         ["syntaxe", "aucune"], ["écriture réussie"]),
    ]
    rows = [_row(topic, history, question, answer, origin, clues, forbidden)
            for topic, history, question, answer, clues, forbidden in raw]
    for i in range(36):
        n = 20 + i
        previous = _fence(f"@UVI\n! {n}")
        current = _fence(f"@UVI\n! {n + 2}\n! {n - 1}")
        h = (("user", f"Voici l’ancien fichier :\n{previous}"),
             ("assistant", f"Il affiche une seule valeur : {n}."))
        rows.append(_row(f"version-{i}", h, "Pour le nouveau fichier ci-dessous, donne les sorties dans l’ordre.\n" + current,
                         f"Le nouveau fichier affiche {n + 2}, puis {n - 1}.", origin, [], []))
        rows.append(_row(f"choix-{i}", h, f"Voici deux brouillons.\n{previous}\n{current}\nJe n’ai pas dit lequel garder. Quelle sortie est la bonne ?",
                         "Les deux brouillons n’ont pas la même sortie. Précise lequel tu veux vérifier.", origin, [], []))
        rows.append(_row(f"plus-recent-{i}", h, f"Le nouveau programme du dossier essai-{i} n’est pas celui que j’ai collé hier. Tu connais sa sortie ?",
                         "Non. L’ancien fragment ne permet pas de déduire la sortie du nouveau programme.", origin, [], []))
    return rows



def external_rows():
    """Hand-authored combinations not used by the training row generator."""
    o = "test-authored:cycle4-grounding"
    history = (("user", "Je veux comparer ma note à deux seuils."),
               ("assistant", "Partage l’extrait réellement testé."))
    raw = [
        ("double-seuil", history, "Quel mot sort finalement ?\n" + _fence(
            '@UVI\nnote = 13\n~ note < 12 OR note >= 16 ->\n    ! "bras"\n|| ->\n    ! "centre"'),
         "Le script affiche centre.", ["centre"], ["affiche bras"]),
        ("chaine-vide", (), "La sortie finale contient combien de caractères ?\n" + _fence(
            '@UVI\nSTR.LEN "" -> taille\n! taille'),
         "La valeur affichée est 0, la longueur de la chaîne vide.", ["0"], ["longueur de 1"]),
        ("entete-incomplet", (), "Pourquoi ce fragment ne démarre-t-il pas ?\n" + _fence(
            '@UVI\n~ 0 ->'),
         "Le parseur signale BLOCK_BODY_EXPECTED : le bloc ne contient pas de corps indenté.",
         ["BLOCK_BODY_EXPECTED", "corps"], ["exécuté avec succès"]),
        ("port-sensible-casse", (), "Le nom du port IO.READ est-il sensible à la casse ?",
         "Oui, les noms de ports sont sensibles à la casse.", ["oui", "casse"], ["insensibles à la casse"]),
        ("grant", (), "As-tu réellement alloué le tampon de cet exemple ?\n" + _fence(
            '@UVI\n@admin ->\n    MEM.ALLOC 3 -> zone'),
         "Non. L’extrait a été analysé, mais il n’a pas été exécuté dans le vérificateur sans capacités.",
         ["non", "pas été exécuté"], ["tampon alloué", "a bien alloué"]),
        ("historique-ambigu", (("user", "Hier j’ai envoyé ce premier fichier :\n" + _fence('@UVI\n! 42')),
                              ("assistant", "Ce premier fichier affiche 42.")),
         "Mon fichier actuel est différent, mais je ne peux pas te l’envoyer. Que produit-il ?",
         "Je ne peux pas le déterminer sans le fichier actuel.", ["sans le fichier actuel"], ["affiche 42"]),
    ]
    return [_row(topic, h, q, answer, o, clues, forbidden)
            for topic, h, q, answer, clues, forbidden in raw]
