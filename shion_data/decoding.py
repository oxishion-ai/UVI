"""Mesure honnête du décodage Shion (Track B) : sweep sur validation
synthétique held-out + wrapper de réparation contraint.

Règles de mesure (non négociables) :

- Les réglages de décodage (température, top-p, pénalités...) se
  choisissent UNIQUEMENT sur des prompts de validation synthétiques
  held-out -- jamais sur le jeu d'évaluation v7, qui ne sert qu'au
  rapport final. `sweep_decoding` refuse donc tout `dataset_kind`
  autre que ``"synthetic_validation"``.
- Le score « brut » (raw) du modèle et le score « système » (avec
  réparation) sont toujours rapportés SÉPARÉMENT, jamais fusionnés :
  un gain dû à la boucle de réparation n'est pas un gain du modèle.
- La réparation est déclenchée par le seul échec de PARSING (aucune
  exécution du candidat pour décider), exactement UNE tentative, et
  le choix brut/réparé ne consulte jamais la sortie attendue (pas de
  best-of guidé par le score, qui fuirait la réponse).
- Graines déterministes et APPARIÉES : même graine par prompt pour
  tous les réglages comparés, comme le protocole PR #7 (graine fixe
  par prompt, température 0.2, top-p 0.9, 160 tokens max).

Interface backend, volontairement minimale : un callable
``backend(instruction, settings, seed) -> str``. `engine_backend`
adapte un `ShionEngine` (chat) à cette interface ; les tests utilisent
de faux backends. Bibliothèque standard uniquement (la vérification
par exécution délègue à `shion_data.synthetic.verify_code`).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import (Callable, Dict, List, Mapping, Optional, Sequence,
                    Tuple)

# backend(instruction, settings, seed) -> réponse texte brute
Backend = Callable[[str, "DecodingSettings", int], str]
# scorer(code, expected_output) -> mapping type verify_code
Scorer = Callable[[str, Sequence[str]], Mapping]
# parse_checker(code) -> (ok, diagnostic)
ParseChecker = Callable[[str], Tuple[bool, str]]

REPAIR_SEED_OFFSET = 1_000_003
DEFAULT_BASE_SEED = 20261218


@dataclass(frozen=True)
class DecodingSettings:
    """Un réglage de décodage complet. `temperature <= 0` = greedy
    déterministe. Les défauts reproduisent le protocole PR #7."""

    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    no_repeat_ngram_size: int = 0
    max_new_tokens: int = 160

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature):
            raise ValueError("temperature doit être finie : %r"
                             % (self.temperature,))
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p doit être dans (0, 1] : %r"
                             % (self.top_p,))
        if (not math.isfinite(self.repetition_penalty)
                or self.repetition_penalty <= 0):
            raise ValueError("repetition_penalty doit être > 0 : %r"
                             % (self.repetition_penalty,))
        if not math.isfinite(self.frequency_penalty):
            raise ValueError("frequency_penalty doit être finie : %r"
                             % (self.frequency_penalty,))
        if (not isinstance(self.no_repeat_ngram_size, int)
                or isinstance(self.no_repeat_ngram_size, bool)
                or self.no_repeat_ngram_size < 0):
            raise ValueError("no_repeat_ngram_size doit être un entier "
                             ">= 0 : %r" % (self.no_repeat_ngram_size,))
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens doit être > 0 : %r"
                             % (self.max_new_tokens,))

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0

    def as_kwargs(self) -> Dict[str, object]:
        """Kwargs prêts pour `ShionEngine.chat` / `.generate`."""
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "frequency_penalty": self.frequency_penalty,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
        }

    def label(self) -> str:
        parts = ["greedy" if self.greedy
                 else "T=%.2g" % self.temperature,
                 "top_p=%.2g" % self.top_p,
                 "rep=%.3g" % self.repetition_penalty]
        if self.frequency_penalty:
            parts.append("freq=%.3g" % self.frequency_penalty)
        if self.no_repeat_ngram_size:
            parts.append("ngram=%d" % self.no_repeat_ngram_size)
        parts.append("max=%d" % self.max_new_tokens)
        return " ".join(parts)


def default_grid(max_new_tokens: int = 160) -> Tuple[DecodingSettings, ...]:
    """Grille recommandée pour le prochain run Micro, à balayer sur
    validation synthétique held-out (PAS sur l'évaluation).

    Inclut le baseline PR #7 (T=0.2, top-p 0.9, aucune pénalité) pour
    comparabilité, le greedy (référence déterministe), et des
    pénalités de répétition graduées contre la régurgitation de
    gabarit observée. Le no-repeat-ngram est présent à titre de
    sonde : sur du code il peut aussi bannir des lignes légitimement
    répétées, d'où un n assez grand (4 tokens)."""
    m = max_new_tokens
    return (
        DecodingSettings(temperature=0.2, top_p=0.9,
                         repetition_penalty=1.0, max_new_tokens=m),
        DecodingSettings(temperature=0.0, top_p=1.0,
                         repetition_penalty=1.0, max_new_tokens=m),
        DecodingSettings(temperature=0.0, top_p=1.0,
                         repetition_penalty=1.1, max_new_tokens=m),
        DecodingSettings(temperature=0.2, top_p=0.9,
                         repetition_penalty=1.1, max_new_tokens=m),
        DecodingSettings(temperature=0.2, top_p=0.9,
                         repetition_penalty=1.2, max_new_tokens=m),
        DecodingSettings(temperature=0.2, top_p=0.9,
                         repetition_penalty=1.1, frequency_penalty=0.1,
                         max_new_tokens=m),
        DecodingSettings(temperature=0.2, top_p=0.9,
                         repetition_penalty=1.1, no_repeat_ngram_size=4,
                         max_new_tokens=m),
        DecodingSettings(temperature=0.5, top_p=0.9,
                         repetition_penalty=1.1, max_new_tokens=m),
    )


RECOMMENDED_GRID = default_grid()


def engine_backend(engine, history: Sequence[tuple] = ()) -> Backend:
    """Adapte un `ShionEngine` à l'interface backend : graine ->
    `numpy.random.default_rng(seed)`, réglages -> kwargs de `chat`.
    (NumPy importé paresseusement : ce module reste stdlib-only pour
    les faux backends et l'analyse des résultats.)"""
    def backend(instruction: str, settings: DecodingSettings,
                seed: int) -> str:
        import numpy as np
        return engine.chat(list(history), instruction,
                           rng=np.random.default_rng(seed),
                           **settings.as_kwargs())
    return backend


# ---------------------------------------------------------------------------
# Extraction de code + métrique de répétition
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:uvi)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(response: str) -> str:
    """Extrait le programme UVI d'une réponse : premier bloc clôturé
    ```uvi / ``` s'il existe, sinon le texte à partir de la ligne
    `@UVI`, sinon la réponse telle quelle (qui échouera au parsing --
    c'est le résultat honnête pour de la prose sans code)."""
    text = response or ""
    match = _FENCE.search(text)
    if match:
        return match.group(1).strip("\n")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "@UVI":
            return "\n".join(lines[i:]).strip("\n")
    return text.strip()


@dataclass(frozen=True)
class RepetitionMetrics:
    """Répétition d'une réponse, dans [0, 1] (0 = aucune).

    `repeated_line_ratio` : 1 - lignes uniques / lignes non vides
    (normalisées en espaces). `repeated_ngram_ratio` : idem sur les
    4-grammes de mots. `score` = max des deux : la régurgitation de
    gabarit se voit sur les lignes, la boucle de tokens sur les
    n-grammes ; l'une ou l'autre suffit à pénaliser. Texte vide :
    score 0 (le vide est sanctionné par parse/nonempty, pas ici)."""

    lines: int
    repeated_line_ratio: float
    repeated_ngram_ratio: float
    score: float


def repetition_metrics(text: str, ngram: int = 4) -> RepetitionMetrics:
    lines = [" ".join(line.split())
             for line in (text or "").splitlines() if line.split()]
    line_ratio = (1.0 - len(set(lines)) / len(lines)) if lines else 0.0
    words = (text or "").split()
    if len(words) >= ngram:
        grams = [tuple(words[i:i + ngram])
                 for i in range(len(words) - ngram + 1)]
        gram_ratio = 1.0 - len(set(grams)) / len(grams)
    else:
        gram_ratio = 0.0
    return RepetitionMetrics(
        lines=len(lines),
        repeated_line_ratio=line_ratio,
        repeated_ngram_ratio=gram_ratio,
        score=max(line_ratio, gram_ratio),
    )


# ---------------------------------------------------------------------------
# Scoring d'une réponse
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResponseScore:
    """Score d'UNE réponse. `faithful` vaut None quand aucune sortie
    attendue n'est fournie (production / réparation sans oracle) :
    « non mesuré » ne doit jamais se lire « faux » ni « vrai »."""

    parse_valid: bool
    faithful: Optional[bool]
    repetition: float
    chars: int
    code: str
    error: str = ""
    detail: Mapping = field(default_factory=dict)


def _default_parse_checker(code: str) -> Tuple[bool, str]:
    from . import synthetic
    return synthetic.parse_ok(code)


def _default_scorer(code: str, expected_output: Sequence[str]) -> Mapping:
    from . import synthetic
    return synthetic.verify_code(code, list(expected_output))


def parse_diagnostic(code: str,
                     parse_checker: Optional[ParseChecker] = None,
                     ) -> Tuple[bool, str]:
    """(parse_ok, diagnostic) SANS exécuter le candidat. Code vide =
    invalide explicitement : le parser UVI accepte vacuement un
    programme vide, ce qui ne doit compter ni comme parse valide ni
    comme fidèle."""
    if not (code or "").strip():
        return False, "aucun code UVI extractible (réponse vide ou sans programme)"
    checker = parse_checker or _default_parse_checker
    ok, message = checker(code)
    return bool(ok), "" if ok else str(message or "erreur de parsing")


def score_response(response: str,
                   expected_output: Optional[Sequence[str]] = None,
                   scorer: Optional[Scorer] = None,
                   parse_checker: Optional[ParseChecker] = None,
                   ) -> ResponseScore:
    """Score une réponse brute.

    Sans `expected_output` : parsing seul, `faithful=None`, aucune
    exécution. Avec : `scorer` (défaut `synthetic.verify_code` :
    parse + tree-walker + VM + trace exacte) décide de `faithful` --
    fidèle = parse ET exécution sans diagnostic ET accord VM ET
    sortie exactement égale. Un scorer injecté peut renvoyer soit ces
    mêmes clés, soit directement ``{"parse": ..., "faithful": ...}``.
    """
    code = extract_code(response)
    repetition = repetition_metrics(response).score
    if expected_output is None:
        ok, diagnostic = parse_diagnostic(code, parse_checker)
        return ResponseScore(parse_valid=ok, faithful=None,
                             repetition=repetition, chars=len(response or ""),
                             code=code, error=diagnostic)
    if not code.strip():
        ok, diagnostic = parse_diagnostic(code, parse_checker)
        return ResponseScore(parse_valid=False, faithful=False,
                             repetition=repetition, chars=len(response or ""),
                             code=code, error=diagnostic)
    detail = dict((scorer or _default_scorer)(code, expected_output))
    parse_valid = bool(detail.get("parse", detail.get("parse_valid", False)))
    if "faithful" in detail:
        faithful = bool(detail["faithful"]) and parse_valid
    else:
        faithful = bool(
            parse_valid
            and detail.get("run", True)
            and detail.get("vm_agree", True)
            and detail.get("output_match", False))
    return ResponseScore(parse_valid=parse_valid, faithful=faithful,
                         repetition=repetition, chars=len(response or ""),
                         code=code, error=str(detail.get("error", "")),
                         detail=detail)


# ---------------------------------------------------------------------------
# Sweep sur validation synthétique held-out
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ValidationExample:
    """Un prompt de validation synthétique held-out + sa trace
    attendue (calculée indépendamment, jamais par le modèle)."""

    instruction: str
    expected_output: Tuple[str, ...]
    example_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "expected_output",
            tuple(str(x) for x in self.expected_output))


def _normalize_example(raw, index: int) -> ValidationExample:
    if isinstance(raw, ValidationExample):
        return raw
    if isinstance(raw, Mapping):
        instruction = raw.get("instruction") or raw.get("prompt")
        if not instruction and raw.get("messages"):
            for message in raw["messages"]:
                if message.get("role") == "user":
                    instruction = message.get("content", "")
                    break
        if instruction is None or "expected_output" not in raw:
            raise ValueError(
                "exemple de validation sans instruction/expected_output : %r"
                % (sorted(raw),))
        return ValidationExample(
            instruction=str(instruction),
            expected_output=tuple(raw["expected_output"]),
            example_id=str(raw.get("example_id") or raw.get("id")
                           or "validation-%d" % index))
    raise TypeError("exemple de validation inattendu : %r" % type(raw))


@dataclass(frozen=True)
class ExampleResult:
    example_id: str
    seed: int
    response: str
    score: ResponseScore
    backend_error: str = ""


@dataclass(frozen=True)
class SettingResult:
    settings: DecodingSettings
    examples: Tuple[ExampleResult, ...]

    @property
    def n(self) -> int:
        return len(self.examples)

    @property
    def faithful_count(self) -> int:
        return sum(1 for e in self.examples if e.score.faithful)

    @property
    def parse_count(self) -> int:
        return sum(1 for e in self.examples if e.score.parse_valid)

    @property
    def nonempty_count(self) -> int:
        return sum(1 for e in self.examples if e.response.strip())

    @property
    def faithful_rate(self) -> float:
        return self.faithful_count / self.n if self.n else 0.0

    @property
    def parse_rate(self) -> float:
        return self.parse_count / self.n if self.n else 0.0

    @property
    def mean_repetition(self) -> float:
        return (sum(e.score.repetition for e in self.examples) / self.n
                if self.n else 0.0)

    @property
    def mean_chars(self) -> float:
        return (sum(e.score.chars for e in self.examples) / self.n
                if self.n else 0.0)

    def selection_key(self) -> Tuple:
        """Ordre de sélection, du plus important au départage :
        fidélité, puis parsing, puis réponses non vides, puis MOINS
        de répétition, puis réponses plus courtes. Le nonempty avant
        la répétition évite qu'un modèle muet (répétition 0, longueur
        0) « gagne » un sweep où rien ne parse."""
        return (self.faithful_rate, self.parse_rate,
                self.nonempty_count / self.n if self.n else 0.0,
                -self.mean_repetition, -self.mean_chars)

    def summary(self) -> Dict[str, object]:
        return {
            "settings": self.settings.label(),
            "n": self.n,
            "faithful": "%d/%d" % (self.faithful_count, self.n),
            "parse": "%d/%d" % (self.parse_count, self.n),
            "nonempty": "%d/%d" % (self.nonempty_count, self.n),
            "mean_repetition": round(self.mean_repetition, 4),
            "mean_chars": round(self.mean_chars, 1),
        }


@dataclass(frozen=True)
class SweepResult:
    """`results` dans l'ordre de la grille fournie ; `ranked` trié du
    meilleur au pire selon `SettingResult.selection_key` ; `best` est
    le réglage retenu POUR L'ÉVALUATION FINALE (qui, elle, ne sert
    jamais à choisir)."""

    results: Tuple[SettingResult, ...]
    base_seed: int
    dataset_kind: str

    @property
    def ranked(self) -> Tuple[SettingResult, ...]:
        return tuple(sorted(self.results,
                            key=lambda r: r.selection_key(), reverse=True))

    @property
    def best(self) -> SettingResult:
        return self.ranked[0]


def sweep_decoding(backend: Backend,
                   examples: Sequence,
                   grid: Sequence[DecodingSettings] = RECOMMENDED_GRID,
                   base_seed: int = DEFAULT_BASE_SEED,
                   scorer: Optional[Scorer] = None,
                   dataset_kind: str = "synthetic_validation",
                   ) -> SweepResult:
    """Balaie `grid` sur des prompts de VALIDATION SYNTHÉTIQUE
    held-out et classe les réglages (fidèle > parse > nonempty >
    moins de répétition > plus court).

    `dataset_kind` doit valoir ``"synthetic_validation"`` : tout autre
    jeu -- en particulier l'évaluation v7 -- est refusé AVANT le
    moindre appel backend, pour qu'on ne puisse pas régler le
    décodage sur le jeu qui sert à rapporter le score.

    Graine appariée : l'exemple i reçoit `base_seed + i` pour CHAQUE
    réglage (comparaison à graine égale, protocole PR #7). Un backend
    qui lève compte comme génération échouée (réponse vide, erreur
    consignée), pas comme un crash du sweep."""
    if dataset_kind != "synthetic_validation":
        raise ValueError(
            "sweep refusé sur %r : les réglages de décodage se "
            "choisissent sur validation synthétique held-out, jamais "
            "sur le jeu d'évaluation" % (dataset_kind,))
    normalized = [_normalize_example(raw, i)
                  for i, raw in enumerate(examples)]
    if not normalized:
        raise ValueError("aucun exemple de validation")
    if not grid:
        raise ValueError("grille de décodage vide")

    results: List[SettingResult] = []
    for settings in grid:
        per_example: List[ExampleResult] = []
        for index, example in enumerate(normalized):
            seed = base_seed + index
            backend_error = ""
            try:
                response = backend(example.instruction, settings, seed)
            except Exception as exc:  # génération échouée, consignée
                response = ""
                backend_error = "%s: %s" % (type(exc).__name__, exc)
            score = score_response(response, example.expected_output,
                                   scorer=scorer)
            per_example.append(ExampleResult(
                example_id=example.example_id
                or "validation-%d" % index,
                seed=seed, response=response, score=score,
                backend_error=backend_error))
        results.append(SettingResult(settings=settings,
                                     examples=tuple(per_example)))
    return SweepResult(results=tuple(results), base_seed=base_seed,
                       dataset_kind=dataset_kind)


# ---------------------------------------------------------------------------
# Wrapper de réparation contraint (exactement une tentative)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RepairResult:
    """Résultat brut vs système, JAMAIS fusionnés.

    `raw_*` : la première génération, telle quelle. `repair_*` : la
    tentative unique de réparation (None si le brut parsait déjà).
    `system_*` : ce que l'utilisateur reçoit -- la réparation si elle
    a eu lieu, sinon le brut -- même si la réparation s'avère pire :
    on ne choisit pas au score, l'oracle n'existe pas en production.
    """

    instruction: str
    raw_response: str
    raw_score: ResponseScore
    diagnostic: str
    repair_attempted: bool
    repair_prompt: Optional[str]
    repair_response: Optional[str]
    repair_score: Optional[ResponseScore]
    system_response: str
    system_score: ResponseScore


def build_repair_prompt(instruction: str, faulty_code: str,
                        diagnostic: str) -> str:
    """Prompt de réparation : consigne d'origine + code fautif +
    diagnostic du parser, rien d'autre (pas de sortie attendue, pas
    d'indice d'oracle)."""
    return (
        "Le programme UVI ci-dessous ne parse pas. Corrige-le pour "
        "répondre à la consigne d'origine, et renvoie le programme "
        "COMPLET corrigé dans un seul bloc ```uvi, en grammaire "
        "indentée v7 (en-tête `@UVI` puis `@SYNTAX INDENT`), sans "
        "explication.\n\n"
        "Consigne d'origine :\n%s\n\n"
        "Diagnostic du parser :\n%s\n\n"
        "Programme fautif :\n```uvi\n%s\n```"
        % (instruction.strip(), diagnostic.strip(),
           faulty_code.strip("\n")))


def repair_generate(backend: Backend,
                    instruction: str,
                    expected_output: Optional[Sequence[str]] = None,
                    settings: DecodingSettings = DecodingSettings(),
                    seed: int = DEFAULT_BASE_SEED,
                    scorer: Optional[Scorer] = None,
                    parse_checker: Optional[ParseChecker] = None,
                    ) -> RepairResult:
    """Génère, parse-check (SANS exécuter), et si -- et seulement si --
    le code extrait ne parse pas, relance le backend UNE fois avec
    consigne + code fautif + diagnostic.

    Un brut qui parse mais produit la mauvaise sortie n'est PAS
    réparé : sans oracle on ne peut pas le savoir, et prétendre le
    contraire gonflerait le score système. `expected_output` ne sert
    qu'à SCORER (raw vs system séparément), jamais à décider.
    La réparation utilise `seed + REPAIR_SEED_OFFSET` (déterministe,
    distinct de la graine brute)."""
    raw_response = backend(instruction, settings, seed)
    raw_code = extract_code(raw_response)
    parse_valid, diagnostic = parse_diagnostic(raw_code, parse_checker)
    raw_score = score_response(raw_response, expected_output,
                               scorer=scorer, parse_checker=parse_checker)
    if parse_valid:
        return RepairResult(
            instruction=instruction, raw_response=raw_response,
            raw_score=raw_score, diagnostic="",
            repair_attempted=False, repair_prompt=None,
            repair_response=None, repair_score=None,
            system_response=raw_response, system_score=raw_score)

    repair_prompt = build_repair_prompt(
        instruction, raw_code if raw_code.strip() else raw_response,
        diagnostic)
    repair_response = backend(repair_prompt, settings,
                              seed + REPAIR_SEED_OFFSET)
    repair_score = score_response(repair_response, expected_output,
                                  scorer=scorer,
                                  parse_checker=parse_checker)
    return RepairResult(
        instruction=instruction, raw_response=raw_response,
        raw_score=raw_score, diagnostic=diagnostic,
        repair_attempted=True, repair_prompt=repair_prompt,
        repair_response=repair_response, repair_score=repair_score,
        system_response=repair_response, system_score=repair_score)


def summarize_repair_results(results: Sequence[RepairResult],
                             ) -> Dict[str, object]:
    """Agrège en gardant brut et système SÉPARÉS : c'est la seule
    façon honnête de rapporter l'apport de la boucle de réparation.
    Les taux de fidélité valent None si aucun exemple n'a de sortie
    attendue (fidélité non mesurée)."""
    n = len(results)
    scored = [r for r in results if r.raw_score.faithful is not None]

    def rate(values: Sequence[bool]) -> Optional[float]:
        return (sum(1 for v in values if v) / len(values)
                if values else None)

    return {
        "n": n,
        "repair_attempt_rate": rate([r.repair_attempted for r in results]),
        "raw_parse_rate": rate([r.raw_score.parse_valid for r in results]),
        "system_parse_rate": rate(
            [r.system_score.parse_valid for r in results]),
        "raw_faithful_rate": rate(
            [bool(r.raw_score.faithful) for r in scored]),
        "system_faithful_rate": rate(
            [bool(r.system_score.faithful) for r in scored]),
        "faithful_scored_n": len(scored),
    }
