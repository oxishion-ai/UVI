"""Aide déterministe extraite de la seule consigne (proposition Ylan).

Extrait noms imposés, variables d'état et types, état à préserver,
constructions demandées et valeurs à reprendre, puis les réinjecte
comme aide explicite dans le prompt. Aucune réponse attendue, aucun
code de référence : uniquement ce que la consigne énonce déjà.
"""
from __future__ import annotations

import re

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_INTEGER = r"-?[0-9]+"
_DECIMAL = _INTEGER + r"\.[0-9]+"
_SCALAR_NUMBER = r"(" + _INTEGER + r"(?:\.[0-9]+)?)(?![\w\"]|[.,][0-9])"


def extract_scaffold(prompt):
    """Retourne le dict d'aide extrait de ``prompt`` (déterministe).

    Le code cité à corriger (blocs ```) n'est jamais une source
    d'exigences : seul le texte de la consigne compte (Ylan
    6425385523). Les littéraux typés sont respectés : ``"42"``
    est une chaîne, pas un entier.
    """
    prompt = re.sub(r"```.*?```", " ", prompt, flags=re.S)
    defs = []
    for name, params in re.findall(
            r"DEF\s+(%s)\s*\(([^)]*)\)" % _IDENT, prompt):
        plist = [p.strip() for p in params.split(",") if p.strip()]
        if name not in [d["name"] for d in defs]:
            defs.append({"name": name, "params": plist})
    state = []
    patterns = [
        r'`(%s)`\s+(?:vaut|=)\s+("[^"]*")' % _IDENT,
        r"`(%s)`\s+vaut\s+%s" % (_IDENT, _SCALAR_NUMBER),
        r"`(%s)`\s+commence à\s+%s" % (_IDENT, _SCALAR_NUMBER),
        r"`(%s)`\s*=\s*%s" % (_IDENT, _SCALAR_NUMBER),
        r"sur\s+`(%s)`\s+de\s+(-?\d+)\s+à\s+-?\d+" % _IDENT,
    ]
    for pat in patterns:
        for name, value in re.findall(pat, prompt):
            if name not in [s["name"] for s in state]:
                kind = ("chaîne" if value.startswith('"')
                        else "réel" if re.fullmatch(_DECIMAL, value)
                        else "entier")
                state.append({"name": name, "value": value,
                              "type": kind})
    protected = []
    for name in re.findall(
            r'`(%s)`\s+(?:vaut\s+(?:"[^"\n]*"|[^"\s]+)\s+et\s+)?(?:ne doit pas changer|doit rester '
            r"inchangé|inchangée|inchangé)" % _IDENT, prompt):
        if name not in protected:
            protected.append(name)
    # Le repli par phrase ne vaut que pour son propre état nommé.
    # Les mots et la ponctuation d'une valeur citée ne sont pas une consigne.
    text = re.sub(r'"[^"\r\n]*"', " ", prompt)
    # Un point entre deux chiffres ASCII appartient au littéral
    # décimal UVI ; un point final reste un séparateur de phrase.
    for sentence in re.split(r"[?!\r\n]|(?<![0-9])\.|\.(?![0-9])", text):
        mentions = list(re.finditer(
            r"État fourni : `(%s)`" % _IDENT, sentence))
        if len(mentions) != 1:
            continue
        mention = mentions[0]
        name = mention.group(1)
        if (name not in protected and re.search(
                r"\b(?:inchang(?:é|ée|és|ées)|ne doit pas changer)\b",
                sentence[mention.end():])):
            protected.append(name)
    # Périmètre explicite seulement ; ne pas déduire une portée
    # de la simple cooccurrence d'un DEF et d'un WHILE.
    scoped_whiles = list(dict.fromkeys(re.findall(
        r"(?:^|[.!?;\n])\s*(?:Utilise|Ajoute|Place)\s+une\s+boucle\s+"
        r"(?:WHILE(?:\s*\(`%%`\))?|`%%`)\s+dans\s+la\s+fonction\s+"
        rf"`({_IDENT})`", prompt, flags=re.IGNORECASE | re.ASCII)))
    constructs = []
    if scoped_whiles or "%%" in prompt or "WHILE" in prompt:
        constructs.append("boucle WHILE (%%)")
    for n in re.findall(r"`%\s*(\d+)`", prompt):
        label = "répétition %% %s" % n
        if label not in constructs:
            constructs.append(label)
    if "~" in prompt:
        constructs.append("condition (~ / ||)")
    if defs:
        constructs.append("fonction DEF + appel CALL")
    backticks = []
    for tok in re.findall(r"`([^`]+)`", prompt):
        if re.fullmatch(_IDENT, tok) and tok not in backticks \
                and tok not in [d["name"] for d in defs]:
            backticks.append(tok)
    numbers = []
    for num in re.findall(r"(?<![\w.])-?\d+(?![\w.])", prompt):
        if num not in numbers:
            numbers.append(num)
    labels = []
    for lab in re.findall(r"«\s*([^»]+?)\s*»", prompt):
        if lab not in labels:
            labels.append(lab)
    return {"defs": defs, "state": state, "protected": protected,
            "constructs": constructs, "identifiers": backticks,
            "numbers": numbers, "labels": labels,
            "scoped_whiles": scoped_whiles}


def scaffold_help(prompt):
    """Contrat minimal : nom/signatures, entrées/types, état à
    préserver, forme de sortie. Rien d'autre."""
    s = extract_scaffold(prompt)
    lines = []
    for d in s["defs"]:
        lines.append(
            "- Nom exact : DEF %s(%s) ; tout appel utilise "
            "exactement %s." % (d["name"], ", ".join(d["params"]),
                                d["name"]))
    for st in s["state"]:
        lines.append("- Entrée : %s = %s (type %s)."
                     % (st["name"], st["value"], st["type"]))
    for name in s["protected"]:
        lines.append("- État à préserver : %s, jamais réassignée "
                     "après sa valeur initiale." % name)
    if s["labels"]:
        lines.append("- Forme de sortie : libellés %s, uniquement "
                     "les lignes demandées, dans l'ordre."
                     % " ; ".join(s["labels"]))
    else:
        lines.append("- Forme de sortie : uniquement les lignes "
                     "demandées, dans l'ordre indiqué.")
    if not (s["defs"] or s["state"] or s["protected"]):
        return ""
    return ("\n\nContrat extrait de la consigne ci-dessus (à "
            "respecter exactement) :\n" + "\n".join(lines))


def apply_scaffold(prompt):
    return prompt + scaffold_help(prompt)
