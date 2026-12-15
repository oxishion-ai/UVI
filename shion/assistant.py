"""Shion local conversation with parser-grounded UVI review.

The analysis path never executes source. Proposed pure programs alone can
be evaluated separately in the bounded, capability-free VM. The optional
language model only returns text; it has no tools.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, fields, is_dataclass
import http.client
import json
import os
import operator
from pathlib import Path
import re
import sys
import threading
from urllib.parse import urlsplit

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "shion-local"
NATIVE_PROTOCOL = "shion-native-v1"
MAX_SOURCE = 24_000
MAX_PROMPT = 10_000
_CODE = re.compile(r"```(?:uvi)?[ \t]*\r?\n(@UVI\b.*?)\r?\n[ \t]*```", re.IGNORECASE | re.DOTALL)
# System message retained as metadata for a human/debugger. The local service
# formats explicit task, raw source and history with the training formatter.
_SYSTEM = "Shion : assistant UVI local, sans accès aux outils."
# Public language reference consumed by the IDE's deterministic tools.
MEMO_UVI = (
    "En UVI, ! affiche et = affecte. DEF f(x) -> ouvre une fonction, _retour est "
    "sa valeur et CALL f(2) -> r la récupère. ~ condition -> ouvre un test, "
    "|| -> est son alternative, % N -> répète N fois, %% condition -> répète "
    "tant que la condition est vraie. Les blocs indentés ont quatre espaces. "
    "Un indice de tableau commence à 0. @admin est réservé à la VM, et ne "
    "donne accès qu'à des tampons bornés, sur autorisation de l'hôte."
)
_LABELS = {
    "DisplayNode": "affichage", "PrintNode": "affichage", "AssignNode": "affectation",
    "TabNode": "opération de tableau",
    "IfNode": "condition", "ForNode": "boucle à nombre fixe",
    "WhileNode": "boucle conditionnelle", "DefNode": "définition de fonction",
    "CallNode": "appel de fonction", "RoutineDefNode": "définition de routine",
    "RoutineCallNode": "appel de routine", "ModuleNode": "chargement de module",
    "ImportNode": "inclusion de module", "InputNode": "saisie",
    "AdminBlockNode": "bloc mémoire", "StopNode": "arrêt du programme",
}
class AssistantError(Exception):
    pass


@dataclass(frozen=True)
class Review:
    details: tuple[str, ...]
    issues: tuple[str, ...]
    tips: tuple[str, ...]
    optimizations: tuple[str, ...] = ()

    def explain(self) -> str:
        if self.issues:
            return "Le parseur UVI a signalé :\n" + "\n".join(self.issues)
        structure = "\n".join(self.details) or "Aucune instruction à expliquer."
        advice = "\n".join(self.tips)
        return ("Structure lue par le parseur UVI :\n" + structure
                + ("\n\nPistes à vérifier :\n" + advice if advice else ""))


def _walk(nodes):
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        if not is_dataclass(node):
            continue
        yield node
        for f in reversed(fields(node)):
            value = getattr(node, f.name)
            if isinstance(value, list):
                stack.extend(reversed(value))


_INTEGER_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _bounded_int(expr, bindings):
    """Recognize a small side-effect-free arithmetic subset, without eval()."""
    if len(expr) > 160:
        return None
    try:
        tree = ast.parse(expr.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None

    def visit(node, depth=0):
        if depth > 12:
            return None
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value if abs(node.value) <= 1_000_000 else None
        if isinstance(node, ast.Name):
            return bindings.get(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _INTEGER_OPS:
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if left is not None and right is not None:
                result = _INTEGER_OPS[type(node.op)](left, right)
                return result if abs(result) <= 1_000_000 else None
        return None

    return visit(tree)


def _literal_loop_candidate(nodes):
    # Only a top-level prefix of pure integer assignments followed by a
    # fixed-count loop containing an assignment and prints of that target.
    from uvi_engine import AssignNode, ForNode, PrintNode, SignatureNode
    bindings = {}
    for node in nodes:
        if isinstance(node, SignatureNode):
            continue
        if isinstance(node, AssignNode) and not node.is_call:
            value = _bounded_int(node.expr, bindings)
            if value is None:
                return ()
            bindings[node.var] = value
            continue
        if not isinstance(node, ForNode) or len(node.body) < 2:
            return ()
        if not re.fullmatch(r"[1-9][0-9]{0,4}", node.count_expr.strip()):
            return ()
        count = int(node.count_expr)
        first, *rest = node.body
        if (not 2 <= count <= 10_000 or not isinstance(first, AssignNode)
                or first.is_call or not re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", first.var)
                or any(not isinstance(p, PrintNode) or p.expr.strip() != first.var
                       for p in rest)):
            return ()
        try:
            expr = ast.parse(first.expr.strip(), mode="eval")
        except (SyntaxError, ValueError, RecursionError):
            return ()
        if any(isinstance(p, ast.Name) and p.id == first.var for p in ast.walk(expr)):
            return ()  # an accumulation is not a loop invariant
        if _bounded_int(first.expr, bindings) is None:
            return ()
        return (f"Déplace \"{first.var} = {first.expr}\" (ligne {first.line}) juste "
                f"avant la boucle (ligne {node.line}). Ce calcul ne dépend d'aucune "
                f"valeur modifiée dans la boucle ; pour une exécution complète, "
                f"l'affectation passe de {count} fois à une seule. "
                "Laisse les affichages dans la boucle.",)
    return ()


def inspect_uvi(source: str) -> Review:
    if len(source) > MAX_SOURCE:
        raise AssistantError("Le script est trop long pour un examen en une fois (24 000 caractères).")
    # Lazy to avoid importing the engine when Shion handles ordinary chat.
    from uvi_engine import UVILexer, UVIParser, UVISyntaxError
    try:
        nodes = UVIParser(UVILexer()).parse_program(source.splitlines())
    except (UVISyntaxError, SyntaxError, RecursionError, ValueError) as exc:
        return Review((), (str(exc)[:500] or "Source trop imbriquée.",), ())
    items, issues, tips = [], [], []
    for node in _walk(nodes):
        kind = type(node).__name__
        raw = getattr(node, "raw", "")
        line = getattr(node, "line", "?")
        if kind == "UnknownNode":
            issues.append(f"Ligne {line} : instruction non reconnue ({str(raw)[:80]}).")
        if kind in _LABELS and len(items) < 14:
            name = (getattr(node, "name", "") or getattr(node, "alias", "")
                    or getattr(node, "var", "") or getattr(node, "condition", "")
                    or getattr(node, "count_expr", "") or getattr(node, "expr", ""))
            detail = str(name).replace("\n", " ")[:110]
            items.append(f"Ligne {line} : {_LABELS[kind]}" + (f" ({detail})." if detail else "."))
        if kind == "WhileNode":
            tips.append(f"Ligne {line} : vérifie que chaque parcours de la boucle peut rendre sa condition fausse.")
        elif kind == "ForNode":
            tips.append(f"Ligne {line} : déplace hors de la boucle un calcul invariant seulement s'il est sans effet et ne dépend d'aucune donnée modifiée.")
    if tips:
        tips.append("Compare les sorties puis mesure les temps avant et après toute modification.")
    optimizations = _literal_loop_candidate(nodes) if not issues else ()
    return Review(tuple(items), tuple(issues[:6]), tuple(dict.fromkeys(tips))[:5], optimizations)


def _preview_pure(source):
    # Source and candidates are never executed in the editor or with its VFS.
    # This optional evaluator rejects anything outside its explicit AST
    # allowlist before obtaining bytecode; no import, input, ports or @admin.
    try:
        from shion_native.sandbox import run_isolated
        from uvi_engine import BytecodeError
    except ImportError:
        return None
    try:
        return run_isolated(source)
    except (BytecodeError, ValueError, SyntaxError, RecursionError, OverflowError):
        return None


def _snapshot(result):
    return json.dumps([result.output, result.variables], sort_keys=True, allow_nan=False)


def _claimed_trace(reply):
    declarations = list(re.finditer(r"\bSortie\s*:\s*", reply, re.IGNORECASE))
    if len(declarations) != 1:
        return None
    try:
        values, _ = json.JSONDecoder().raw_decode(reply[declarations[0].end():])
    except (ValueError, RecursionError):
        return None
    if isinstance(values, list) and all(type(value) in (str, int, float, bool) for value in values):
        return [str(value) for value in values]
    return None


def local_key_path():
    root = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[1])
    return Path(os.environ.get("SHION_LOCAL_KEY_FILE", root / ".shion.local.key"))


def local_server_key():
    try:
        with local_key_path().open(encoding="ascii") as f:
            key = f.read(129).strip()
    except (OSError, UnicodeError):
        return ""
    return key if re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", key) else ""


def _endpoint(url: str):
    try:
        parts = urlsplit(url)
        port = parts.port or 80
    except ValueError as exc:
        raise AssistantError("Adresse de serveur Shion invalide.") from exc
    if (parts.scheme != "http" or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parts.username is not None or parts.password is not None
            or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise AssistantError("Shion n'accepte qu'un serveur HTTP de boucle locale (127.0.0.1 ou ::1).")
    return "127.0.0.1" if parts.hostname == "localhost" else parts.hostname, port


class ShionAssistant:
    nom_affichage = "Shion"

    def __init__(self, base_url=DEFAULT_URL, model_name=DEFAULT_MODEL, api_key="",
                 temperature=0.25, max_tokens=300, timeout=60):
        self._host, self._port = _endpoint(base_url)
        if not model_name.strip() or len(model_name) > 160:
            raise AssistantError("Nom de modèle Shion non valide.")
        if not 0 <= temperature <= 1 or not 16 <= max_tokens <= 1024:
            raise AssistantError("Température attendue : 0 à 1 ; budget : 16 à 1024 jetons.")
        self.base_url, self.model_name, self.api_key = base_url, model_name, api_key
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self._history = []
        self._history_lock = threading.Lock()
        self._history_generation = 0

    def reset_history(self):
        with self._history_lock:
            self._history.clear()
            self._history_generation += 1

    def _request(self, method, path, body=None):
        headers = {"Content-Type": "application/json"}
        key = self.api_key or local_server_key()
        if key:
            headers["Authorization"] = "Bearer " + key
        conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise AssistantError(f"Le serveur local Shion a répondu HTTP {response.status}. Vérifie le modèle et la configuration.")
            if response.getheader("X-Shion-Protocol") != NATIVE_PROTOCOL:
                raise AssistantError("Le service local n'utilise pas le protocole Shion natif.")
            raw = response.read(256 * 1024 + 1)
            if len(raw) > 256 * 1024:
                raise AssistantError("Réponse locale Shion trop volumineuse.")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise AssistantError("Réponse locale Shion illisible.")
            return result
        except (OSError, http.client.HTTPException, UnicodeError, ValueError) as exc:
            raise AssistantError("Serveur de conversation Shion indisponible. Démarre le serveur local depuis les paramètres.") from exc
        finally:
            conn.close()

    def models(self):
        data = self._request("GET", "/v1/models").get("data")
        if not isinstance(data, list):
            raise AssistantError("Liste de modèles Shion illisible.")
        return [row["id"] for row in data if isinstance(row, dict) and isinstance(row.get("id"), str)]

    def complete(self, prompt, remember=True, *, source=None, review_mode=None):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise AssistantError("La demande doit contenir 1 à 10 000 caractères.")
        if source is None and prompt.startswith("@UVI\n"):
            source, prompt = prompt, "Explique ce script UVI."
        if source is None and (match := _CODE.search(prompt)):
            source = match.group(1)
            prompt = (prompt[:match.start()] + prompt[match.end():]).strip() or "Explique ce script UVI."
        review = inspect_uvi(source) if source is not None else None
        if review and review.issues and review_mode != "reparer":
            return review.explain()
        before = None
        optimize = review and (review_mode == "optimiser" or (
            review_mode is None and re.search(r"\boptimis\w*\b", prompt, re.IGNORECASE)
        ))
        if optimize:
            proven = "\n".join(review.optimizations)
            if proven:
                return review.explain() + "\n\nOptimisation statique :\n" + proven + "\nAucun code exécuté ni réécrit."
            before = _preview_pure(source)
            if before is None or before.trapped:
                return review.explain() + "\n\nAucune optimisation sûre vérifiable sur ce script."
        task = {"generer": "generate", "deboguer": "diagnose", "reparer": "repair"}.get(
            review_mode, "optimize" if optimize else "explain" if review else "chat"
        )
        current = prompt
        if review:
            current += "\n\nAnalyse vérifiée :\n" + review.explain()
        text = source if source is not None and task != "generate" else prompt
        messages = [{"role": "system", "content": _SYSTEM}]
        with self._history_lock:
            generation = self._history_generation
            previous = tuple(self._history)
        history = []
        if task == "chat":
            for question, answer in previous:
                history.extend((("user", question), ("assistant", answer)))
                messages.extend(({"role": "user", "content": question},
                                 {"role": "assistant", "content": answer}))
        messages.append({"role": "user", "content": current})
        body = json.dumps({"model": self.model_name, "messages": messages,
                           "temperature": self.temperature, "max_tokens": self.max_tokens,
                           "stream": False, "uvi_task": task,
                           "uvi_text": text, "uvi_history": history}).encode()
        try:
            result = self._request("POST", "/v1/chat/completions", body)
            try:
                reply = result["choices"][0]["message"]["content"]
            except (TypeError, KeyError, IndexError) as exc:
                raise AssistantError("Le modèle local n'a renvoyé aucune réponse exploitable.") from exc
            if not isinstance(reply, str) or not reply.strip():
                raise AssistantError("Le modèle local a renvoyé une réponse vide.")
        except AssistantError:
            if review:
                return review.explain() + "\n\nConversation locale indisponible ; analyse statique uniquement."
            raise
        if remember and source is None and review_mode is None:
            with self._history_lock:
                if generation == self._history_generation:
                    self._history = (self._history + [(prompt[:1500], reply[:2000])])[-3:]
        review_note = ""
        if task in {"generate", "repair", "optimize"}:
            match = _CODE.fullmatch(reply.strip())
            candidate = match.group(1) if match else reply.strip()
            if not candidate.startswith("@UVI\n"):
                return (review.explain() + "\n\n" if review else "") + (
                    "Proposition refusée : Shion n'a pas produit un script @UVI complet."
                )
            errors = inspect_uvi(candidate).issues
            if errors or len(candidate.splitlines()) < 2:
                problem = errors[0] if errors else "programme vide."
                return (review.explain() + "\n\n" if review else "") + (
                    "Syntaxe proposée refusée par le parseur : " + problem
                )
            after = _preview_pure(candidate)
            if task == "optimize":
                try:
                    acceptable = (after is not None and not after.trapped and before is not None
                                  and after.steps < before.steps and _snapshot(after) == _snapshot(before))
                except (TypeError, ValueError):
                    acceptable = False
                if not acceptable:
                    return review.explain() + (
                        "\n\nOptimisation refusée : pas de réduction des pas VM avec conservation "
                        "des sorties et de l'état final dans l'essai isolé."
                    )
                evidence = (f"Essai VM isolé : {before.steps} → {after.steps} pas, "
                            "mêmes sorties et mêmes variables finales sur cet essai. "
                            "Ce n'est pas une preuve d'équivalence générale.")
            elif after is not None and after.trapped:
                return (review.explain() + "\n\n" if review else "") + (
                    "Proposition refusée : l'essai VM isolé s'est arrêté (" + after.trapped + ")."
                )
            elif after is not None:
                output = json.dumps(after.output[:8], ensure_ascii=False)[:320]
                evidence = ("Syntaxe vérifiée. Essai VM sans capacités : sortie observée "
                            + output + ". L'intention n'a pas été vérifiée.")
            else:
                evidence = ("Syntaxe vérifiée. Pas d'essai VM : vérification non disponible "
                            "ou construction hors du sous-ensemble sans capacités.")
            reply = "```uvi\n" + candidate + "\n```\n\n" + evidence
        elif review:
            for snippet in list(_CODE.finditer(reply))[:3]:
                errors = inspect_uvi(snippet.group(1)).issues
                if errors:
                    return review.explain() + "\n\nSyntaxe proposée refusée par le parseur : " + errors[0]
            if task == "explain":
                actual = _preview_pure(source)
                if actual is not None and actual.trapped:
                    return review.explain() + (
                        "\n\nEssai VM interrompu (" + actual.trapped
                        + "). Explication générée non affichée."
                    )
                if actual is not None:
                    output = json.dumps(actual.output[:8], ensure_ascii=False)[:320]
                    if _claimed_trace(reply) != actual.output:
                        return review.explain() + (
                            "\n\nSortie observée en VM isolée : " + output
                            + ". Explication générée non affichée : sa trace manque ou diffère."
                        )
                    review_note = "\n\nSortie observée en VM isolée : " + output + "."
                else:
                    review_note = "\n\nAucun essai VM ; résultat non vérifié."
            else:
                review_note = ""
        if review:
            return review.explain() + review_note + "\n\nSuggestion de Shion (texte non vérifié) :\n" + reply.strip()
        return reply.strip()
