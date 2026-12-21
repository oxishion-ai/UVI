"""Parité DEF + WHILE tree-walker / VM (directive Axel 2026-12-21).

Séquence audit & parité v9.0.0, référence épinglée par Ylan : `0c29e4a`
(`uvi_engine.py` identique octet pour octet à la tête PR #13 `10ad58d`
au moment de l'écriture ; vérifié par sha256). Piko exécute en local CPU
uniquement : HeadlessHost / UVIEngine (▶ EXÉCUTER) contre compile_and_run
(⚡ EXÉCUTER VM), égalité stricte des sorties, des variables finales et
des codes d'erreur/traps. Ylan audite la chaîne et propose une seule
cause / un correctif atomique par passe ; ce fichier est rejoué en
non-régression après chaque correctif validé.

Les divergences réelles trouvées à la première passe sont en
``xfail(strict=True)`` : le jour où un correctif les ferme, XPASS strict
fera échouer la suite et forcera le retrait du marqueur (pas de
divergence silencieusement oubliée, pas de faux positif de parité).
"""
import re

import pytest

from conftest import U

HEADER = "@UVI\n@SYNTAX INDENT\n"
_CODE_RE = re.compile(r"\[([A-Z_]+)\]")


def run_both(source, limits=None, **vm_kwargs):
    """Exécute le même script dans les deux moteurs, mêmes limites.

    Retourne (tw, vm) où chaque côté est un dict :
    sortie (list[str]), code (premier code d'erreur assaini ou None),
    variables finales (dict), exception (nom de classe ou None).
    """
    limits = limits or U.DEFAULT_RESOURCE_LIMITS
    hote = U.HeadlessHost()
    moteur = U.UVIEngine(hote, U.InMemoryVFS(), limits=limits)
    tw_exc = None
    try:
        moteur.run_sequence(source.splitlines())
    except Exception as exc:  # le tree-walker journalise en principe
        tw_exc = type(exc).__name__
    tw_code = None
    for erreur in hote.erreurs:
        codes = _CODE_RE.findall(erreur)
        if codes:
            # Dernier crochet = sous-code précis (ex. BLOCK_HEADER_ARROW
            # après INDENT_SYNTAX) ; les erreurs runtime n'en ont qu'un.
            tw_code = codes[-1]
            break
    tw = {"sortie": list(hote.sortie), "code": tw_code,
          "variables": dict(moteur.memoire), "exception": tw_exc}

    vm_exc = None
    try:
        r = U.compile_and_run(source.splitlines(), U.UVIParser(U.UVILexer()),
                              U.UVIBytecodeCompilerV2(), vfs=U.InMemoryVFS(),
                              limits=limits, **vm_kwargs)
        vm = {"sortie": [str(x) for x in r.output], "code": r.trapped,
              "variables": dict(r.variables), "exception": None}
    except Exception as exc:  # syntaxe / compilation : remonte côté VM
        vm_exc = exc
        codes = _CODE_RE.findall(str(exc))
        vm = {"sortie": [], "code": codes[-1] if codes else None,
              "variables": {}, "exception": type(exc).__name__}
    return tw, vm


def assert_parity(source, limits=None, **vm_kwargs):
    tw, vm = run_both(source, limits=limits, **vm_kwargs)
    assert tw["sortie"] == vm["sortie"], (tw, vm)
    assert tw["code"] == vm["code"], (tw, vm)
    assert tw["variables"] == vm["variables"], (tw, vm)
    return tw, vm


# ----------------------------------------------------------------------
# Cas conformes à la première passe (CPU local, référence 0c29e4a)
# ----------------------------------------------------------------------

PARITY_CASES = [
    ("simple_sum",
     "DEF somme(n) ->\n    total = 0\n    i = 1\n    %% i <= n ->\n"
     "        total = total + i\n        i = i + 1\n    _retour = total\n"
     "CALL somme(4) -> r\n! r\n! total"),  # total local : "" des deux côtés
    ("zero_turn",
     "DEF f(n) ->\n    tours = 0\n    %% n > 0 ->\n        n = n - 1\n"
     "        tours = tours + 1\n    _retour = tours\nCALL f(0) -> r\n! r"),
    ("one_turn",
     "DEF f(n) ->\n    tours = 0\n    %% n > 0 ->\n        n = n - 1\n"
     "        tours = tours + 1\n    _retour = tours\nCALL f(1) -> r\n! r"),
    ("call_inside_while",
     "DEF double(x) ->\n    _retour = x * 2\nDEF f(n) ->\n    total = 0\n"
     "    i = 0\n    %% i < n ->\n        CALL double(i) -> d\n"
     "        total = total + d\n        i = i + 1\n    _retour = total\n"
     "CALL f(4) -> r\n! r"),
    ("bounded_recursion_with_while",
     "DEF f(n) ->\n    total = 0\n    %% n > 0 ->\n"
     "        CALL f(n - 1) -> sub\n        total = total + 1\n"
     "        n = 0\n    _retour = total\nCALL f(3) -> r\n! r"),
    ("global_scope_preserved",
     "total = 99\nDEF f(n) ->\n    total = 0\n    %% n > 0 ->\n"
     "        total = total + n\n        n = n - 1\n    _retour = total\n"
     "CALL f(3) -> r\n! r\n! total"),
    ("param_shadow_no_leak",
     "n = 42\nDEF f(n) ->\n    %% n > 0 ->\n        n = n - 1\n"
     "    _retour = n\nCALL f(2) -> r\n! r\n! n"),
    ("retour_no_leak",
     "_retour = 7\nDEF f(n) ->\n    %% n > 0 ->\n        n = n - 1\n"
     "    _retour = n\nCALL f(2) -> r\n! r\n! _retour"),
    ("no_retour",
     "DEF f(n) ->\n    %% n > 0 ->\n        n = n - 1\n"
     "CALL f(2) -> r\n! r"),
    ("nested_while_small",
     "DEF f(n) ->\n    total = 0\n    i = 0\n    %% i < n ->\n"
     "        j = 0\n        %% j < n ->\n            total = total + 1\n"
     "            j = j + 1\n        i = i + 1\n    _retour = total\n"
     "CALL f(3) -> r\n! r"),
    ("nested_while_200",
     "DEF f(n) ->\n    total = 0\n    i = 0\n    %% i < n ->\n"
     "        j = 0\n        %% j < n ->\n            total = total + 1\n"
     "            j = j + 1\n        i = i + 1\n    _retour = total\n"
     "CALL f(200) -> r\n! r"),
    ("while_with_nested_if",
     "DEF f(n) ->\n    total = 0\n    i = 0\n    %% i < n ->\n"
     "        ~ i % 2 == 0 ->\n            total = total + i\n"
     "        i = i + 1\n    _retour = total\nCALL f(6) -> r\n! r"),
    ("float_condition",
     "DEF f(x) ->\n    t = 0\n    %% x > 0.5 ->\n        x = x / 2\n"
     "        t = t + 1\n    _retour = t\nCALL f(4) -> r\n! r"),
    ("string_condition",
     "DEF f(s) ->\n    t = 0\n    %% s != \"\" ->\n        t = t + 1\n"
     "        s = \"\"\n    _retour = t\nCALL f(\"abc\") -> r\n! r"),
    ("bool_condition",
     "DEF f(n) ->\n    t = 0\n    %% n > 0 AND t < 2 ->\n"
     "        t = t + 1\n        n = n - 1\n    _retour = t\n"
     "CALL f(5) -> r\n! r"),
    ("two_calls_no_state_leak",
     "DEF f(n) ->\n    t = 0\n    %% n > 0 ->\n        t = t + n\n"
     "        n = n - 1\n    _retour = t\nCALL f(3) -> a\n"
     "CALL f(2) -> b\n! a\n! b"),
    ("tab_inside_while",
     "TAB t = 3, 2, 1\nDEF f(n) ->\n    total = 0\n    i = 0\n"
     "    %% i < n ->\n        TAB.GET t -> i -> v\n"
     "        total = total + v\n        i = i + 1\n    _retour = total\n"
     "CALL f(3) -> r\n! r"),
    # @STOP dans WHILE : sortie identique mais variables finales
    # divergentes (destination pré-créée TW) -> xfail plus bas.
]


@pytest.mark.parametrize("name,body", PARITY_CASES,
                         ids=[n for n, _ in PARITY_CASES])
def test_def_while_parity(name, body):
    assert_parity(HEADER + body)


# ----------------------------------------------------------------------
# Plafonds : bornes exactes des deux côtés, mêmes limites imposées
# ----------------------------------------------------------------------

def _counting(n):
    return (HEADER + "DEF f(n) ->\n    t = 0\n    %% t < n ->\n"
            "        t = t + 1\n    _retour = t\n"
            f"CALL f({n}) -> r\n! r")


@pytest.mark.parametrize("n", [9999, 10000])
def test_loop_cap_boundary_ok_both(n):
    tw, vm = assert_parity(_counting(n))
    assert tw["sortie"] == [str(n)] and tw["code"] is None


def test_loop_cap_exceeded_both_infinite_loop():
    tw, vm = run_both(_counting(10001))
    assert tw["sortie"] == vm["sortie"] == []
    assert tw["code"] == vm["code"] == "INFINITE_LOOP"


def test_infinite_while_in_def_both():
    src = (HEADER + "DEF f(n) ->\n    %% n > 0 ->\n        n = n + 1\n"
           "    _retour = n\nCALL f(1) -> r\n! r")
    tw, vm = run_both(src)
    assert tw["sortie"] == vm["sortie"] == []
    assert tw["code"] == vm["code"] == "INFINITE_LOOP"


def _recursing(n):
    return (HEADER + "DEF f(n) ->\n    %% n > 0 ->\n"
            "        CALL f(n - 1) -> sub\n        n = 0\n"
            f"    _retour = n\nCALL f({n}) -> r\n! r")


@pytest.mark.parametrize("n", [48, 49])
def test_call_depth_boundary_ok_both(n):
    tw, vm = assert_parity(_recursing(n))
    assert tw["code"] is None


@pytest.mark.parametrize("n", [50, 51, 60])
def test_call_depth_exceeded_both_max_recursion(n):
    tw, vm = run_both(_recursing(n))
    assert tw["sortie"] == vm["sortie"] == []
    assert tw["code"] == vm["code"] == "MAX_RECURSION"


def test_call_depth_same_custom_limit_both():
    limits = U.UVIResourceLimits(max_call_depth=5)
    tw, vm = run_both(_recursing(20), limits=limits)
    assert tw["code"] == vm["code"] == "MAX_RECURSION"
    tw, vm = run_both(_recursing(3), limits=limits)
    assert tw["sortie"] == vm["sortie"] == ["0"]
    assert tw["code"] == vm["code"] is None


# ----------------------------------------------------------------------
# Erreurs dans le corps WHILE : sortie avant trap et code identiques
# ----------------------------------------------------------------------

def test_division_by_zero_output_before_trap_both():
    src = (HEADER + "DEF f(n) ->\n    %% n >= 0 ->\n        ! n\n"
           "        x = 10 / n\n        n = n - 1\n    _retour = x\n"
           "CALL f(2) -> r\n! r")
    tw, vm = run_both(src)
    assert tw["sortie"] == vm["sortie"] == ["2", "1", "0"]
    assert tw["code"] == vm["code"] == "DIVISION_BY_ZERO"


@pytest.mark.parametrize("body,code", [
    ("DEF g(a, b) ->\n    _retour = a\nDEF f(n) ->\n    %% n > 0 ->\n"
     "        CALL g(n) -> d\n        n = n - 1\n    _retour = n\n"
     "CALL f(2) -> r\n! r", "WRONG_ARG_COUNT"),
    ("DEF f(n) ->\n    %% n > 0 ->\n        CALL inconnue(n) -> d\n"
     "        n = n - 1\n    _retour = n\nCALL f(2) -> r\n! r",
     "UNKNOWN_FUNCTION"),
])
def test_call_errors_inside_while_both(body, code):
    tw, vm = run_both(HEADER + body)
    assert tw["sortie"] == vm["sortie"] == []
    assert tw["code"] == vm["code"] == code


def test_syntax_error_code_same_both_sides():
    # IF en une ligne dans un corps indenté : rejeté des deux côtés avec
    # le même identifiant (journalisé TW, exception VM).
    src = (HEADER + "DEF f(n) ->\n    total = 0\n    i = 0\n"
           "    %% i < n ->\n        ~ i % 2 == 0 -> total = total + i\n"
           "        i = i + 1\n    _retour = total\nCALL f(6) -> r\n! r")
    tw, vm = run_both(src)
    assert tw["sortie"] == vm["sortie"] == []
    assert tw["code"] == vm["code"] == "BLOCK_HEADER_ARROW"


# ----------------------------------------------------------------------
# Débogueur : pause sur les mêmes lignes du corps WHILE
# ----------------------------------------------------------------------

_DEBUG_SRC = (HEADER + "DEF f(n) ->\n    t = 0\n    %% n > 0 ->\n"
              "        t = t + n\n        n = n - 1\n    _retour = t\n"
              "CALL f(3) -> r\n! r")


@pytest.mark.parametrize("line", [5, 6, 7, 8])
def test_debugger_breakpoint_same_line_both(line):
    hote = U.HeadlessHost()
    moteur = U.UVIEngine(hote, U.InMemoryVFS())
    moteur.debugger = U.UVIDebugger()
    moteur.debugger.set_breakpoint(line)
    with pytest.raises(U.UVIDebugPause) as tw_pause:
        moteur.run_sequence(_DEBUG_SRC.splitlines())

    parser = U.UVIParser(U.UVILexer())
    bytecode = U.UVIBytecodeCompilerV2().compile_program(
        parser.parse_program(_DEBUG_SRC.splitlines()))
    vm = U.UVIVirtualMachine(vfs=U.InMemoryVFS())
    vm.debugger = U.UVIDebugger()
    vm.debugger.set_breakpoint(line)
    with pytest.raises(U.UVIDebugPause) as vm_pause:
        vm.run(bytecode)

    assert tw_pause.value.pause_result.line == line
    assert vm_pause.value.pause_result.line == line


# ----------------------------------------------------------------------
# DIVERGENCES RÉELLES (première passe, référence 0c29e4a) -- xfail strict
# ----------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason=(
    "WHILE imbriqué 300x300 dans DEF : chaque boucle est loin du plafond "
    "10000, le tree-walker termine (90000) mais la VM trappe RUNAWAY "
    "(max_steps=2_000_000, aucun équivalent steps côté tree-walker). "
    "Plafond d'étapes VM sans pendant TW : divergence de comportement "
    "sur programme légitime, à arbitrer par Ylan (une cause par passe)."))
def test_nested_while_300_steps_parity():
    src = (HEADER + "DEF f(n) ->\n    total = 0\n    i = 0\n"
           "    %% i < n ->\n        j = 0\n        %% j < n ->\n"
           "            total = total + 1\n            j = j + 1\n"
           "        i = i + 1\n    _retour = total\nCALL f(300) -> r\n! r")
    assert_parity(src)


@pytest.mark.xfail(strict=True, reason=(
    "Variable indéfinie lue dans le corps WHILE : même sortie vide, mais "
    "code TW EXPR_EVAL_FAILED contre code VM INVALID_OPERATION. "
    "Les codes d'erreur/traps ne sont pas en parité sur ce cas."))
def test_undefined_var_in_while_code_parity():
    src = (HEADER + "DEF f(n) ->\n    %% n > 0 ->\n"
           "        total = total + n\n        n = n - 1\n"
           "    _retour = total\nCALL f(3) -> r\n! r")
    assert_parity(src)


@pytest.mark.xfail(strict=True, reason=(
    "État final après trap dans DEF+WHILE : le tree-walker pré-crée la "
    "destination du CALL (r='') et la conserve après DIVISION_BY_ZERO, "
    "la VM ne la crée pas (variables sans 'r'). Variables finales "
    "divergentes alors que sortie et code sont identiques."))
def test_final_variables_after_trap_parity():
    src = (HEADER + "avant = 5\nDEF f(n) ->\n    %% n >= 0 ->\n"
           "        x = 10 / n\n        n = n - 1\n    _retour = x\n"
           "CALL f(1) -> r\napres = 9\n! r")
    assert_parity(src)


@pytest.mark.xfail(strict=True, reason=(
    "Même famille que l'état final après trap : @STOP dans le corps "
    "WHILE donne la même sortie (['3']) des deux côtés, mais le "
    "tree-walker conserve r='' (destination du CALL pré-créée) là où "
    "la VM n'a pas de 'r'."))
def test_stop_inside_while_final_variables_parity():
    src = (HEADER + "DEF f(n) ->\n    %% n > 0 ->\n        ! n\n"
           "        @STOP\n        n = n - 1\n    _retour = n\n"
           "CALL f(3) -> r\n! r\n! \"after\"")
    assert_parity(src)


# ----------------------------------------------------------------------
# Inspection Axel 2026-12-21 (5 frictions) -- vérification CPU locale
# sur référence 0c29e4a / passe 1 b09432a. Confirmé / réfuté par cas.
# ----------------------------------------------------------------------

LEGACY = "@UVI\n@SYNTAX LEGACY\n"


def test_pipe_flat_in_def_while_body_single_instruction():
    # CONFIRMÉ (legacy une ligne) : _parse_def découpe tous les '|' au
    # niveau DEF ; WhileNode.body ne reçoit que la 1re instruction,
    # i = i + 1 est après la boucle. Les deux moteurs partagent le
    # parseur : parité d'échec (INFINITE_LOOP), pas divergence.
    src = (LEGACY + "DEF f(n) -> i = 0 | a = 0 | %% i < n -> a = a + 1"
           " | i = i + 1 | _retour = a\nCALL f(3) -> r\n! r")
    nodes = U.UVIParser(U.UVILexer()).parse_program(src.splitlines())
    while_node = nodes[0].body[2]
    assert isinstance(while_node, U.WhileNode)
    assert len(while_node.body) == 1
    tw, vm = run_both(src)
    assert tw["code"] == vm["code"] == "INFINITE_LOOP"
    # Variante terminante : a n'est incrémenté qu'une fois après la
    # boucle (10, pas 30), identique des deux côtés.
    src2 = (LEGACY + "DEF f(n) -> i = 0 | a = 0 | %% i < n -> i = i + 1"
            " | a = a + 10 | _retour = a\nCALL f(3) -> r\n! r")
    tw, vm = assert_parity(src2)
    assert tw["sortie"] == ["10"]
    # Nuance : au top-level, le corps WHILE reçoit les deux
    # instructions séparées par '|' (pas de découpage DEF préalable).
    src3 = LEGACY + "i = 0\na = 0\n%% i < 3 -> a = a + 1 | i = i + 1\n! a"
    tw, vm = assert_parity(src3)
    assert tw["sortie"] == ["3"]


@pytest.mark.xfail(strict=True, reason=(
    "Portée DEF : le tree-walker copie la mémoire de l'appelant "
    "(portée dynamique : B lit seuil=10 local à A, sortie 10), la VM "
    "chaîne sur global_frame (lexicale globale : seuil='' -> trap "
    "INVALID_OPERATION). Confirmé legacy ET indent. Avec seuil=4 "
    "global : TW 10, VM 4."))
@pytest.mark.parametrize("src", [
    LEGACY + "DEF B() -> t = 0 | %% t < seuil -> t = t + 1 | _retour = t\n"
    "DEF A() -> seuil = 10 | CALL B() -> r | _retour = r\n"
    "CALL A() -> r\n! r",
    HEADER + "DEF B() ->\n    t = 0\n    %% t < seuil ->\n"
    "        t = t + 1\n    _retour = t\nDEF A() ->\n    seuil = 10\n"
    "    CALL B() -> r\n    _retour = r\nCALL A() -> r\n! r",
], ids=["legacy", "indent"])
def test_def_scoping_dynamic_vs_lexical_parity(src):
    assert_parity(src)


def _debug_pause_both(src, line, condition):
    hote = U.HeadlessHost()
    moteur = U.UVIEngine(hote, U.InMemoryVFS())
    moteur.debugger = U.UVIDebugger()
    moteur.debugger.set_breakpoint(line, condition)
    try:
        moteur.run_sequence(src.splitlines())
        tw = None
    except U.UVIDebugPause as pause:
        tw = dict(pause.pause_result.variables)
    bytecode = U.UVIBytecodeCompilerV2().compile_program(
        U.UVIParser(U.UVILexer()).parse_program(src.splitlines()))
    vm = U.UVIVirtualMachine(vfs=U.InMemoryVFS())
    vm.debugger = U.UVIDebugger()
    vm.debugger.set_breakpoint(line, condition)
    try:
        vm.run(bytecode)
        vm_vars = None
    except U.UVIDebugPause as pause:
        vm_vars = dict(pause.pause_result.variables)
    return tw, vm_vars


_LEGACY_ONELINE = (LEGACY + "DEF f(n) -> i = 0 | %% i < n -> i = i + 1"
                   " | _retour = i\nCALL f(10) -> r\n! r")
_INDENT_LOOP = (HEADER + "DEF f(n) ->\n    i = 0\n    %% i < n ->\n"
                "        i = i + 1\n    _retour = i\n"
                "CALL f(10) -> r\n! r")
# Lignes AST (en-tête retiré) : legacy DEF/WHILE/corps = 1 ;
# indent DEF=1, i=0:2, en-tête WHILE=3, corps=4.


@pytest.mark.xfail(strict=True, reason=(
    "Débogueur une ligne (legacy) : point d'arrêt conditionnel i == 5 "
    "sur la ligne DEF+WHILE -- le tree-walker évalue à chaque "
    "exec_node (pause i=5), la VM ne check_line qu'au changement de "
    "ligne (last_debug_line) donc jamais après le 1er passage : "
    "aucune pause. Confirmé tel qu'inspecté."))
def test_debugger_conditional_oneline_while_parity():
    tw, vm = _debug_pause_both(_LEGACY_ONELINE, 1, "i == 5")
    assert tw is not None and tw.get("i") == 5
    assert vm is not None and vm.get("i") == 5


@pytest.mark.xfail(strict=True, reason=(
    "Débogueur indent, en-tête WHILE (ligne AST 3), condition i == 5 : "
    "INVERSE de l'inspection -- le tree-walker ne check que l'entrée "
    "du WhileNode (i=0, jamais de pause), la VM ré-évalue l'en-tête à "
    "chaque tour car la ligne du corps diffère (pause i=5)."))
def test_debugger_conditional_indent_while_header_parity():
    tw, vm = _debug_pause_both(_INDENT_LOOP, 3, "i == 5")
    assert (tw is None) == (vm is None)


def test_debugger_conditional_indent_while_body_both():
    # Corps indent (ligne AST 4) : parité, pause i=5 des deux côtés.
    tw, vm = _debug_pause_both(_INDENT_LOOP, 4, "i == 5")
    assert tw is not None and tw.get("i") == 5
    assert vm is not None and vm.get("i") == 5


@pytest.mark.xfail(strict=True, reason=(
    "Plafonds : DEF+WHILE répété -- avec max_steps VM injecté, la VM "
    "trappe RUNAWAY là où le tree-walker (aucun compteur global "
    "d'instructions ; seuls MAX_LOOP_ITERATIONS par WhileNode et "
    "MAX_FUNCTION_CALLS=5000) termine. Au défaut 2_000_000 : "
    "300 appels x 2000 tours = TW 600000 OK, VM RUNAWAY vers i=52."))
def test_repeated_def_while_steps_ceiling_parity():
    src = (HEADER + "DEF f(n) ->\n    t = 0\n    %% t < n ->\n"
           "        t = t + 1\n    _retour = t\ntotal = 0\ni = 0\n"
           "%% i < 10 ->\n    CALL f(100) -> r\n"
           "    total = total + r\n    i = i + 1\n! total")
    tw, vm = run_both(src, max_steps=500)
    assert tw["sortie"] == vm["sortie"]
    assert tw["code"] == vm["code"]


@pytest.mark.xfail(strict=True, reason=(
    "CALL dans la condition WHILE : échec des deux côtés confirmé, "
    "mais codes non en parité -- TW EXPR_EVAL_FAILED (runtime), VM "
    "BytecodeError à la compilation sans code assaini. Idem forme "
    "nue est_valide(i) == 1."))
def test_call_in_while_condition_parity():
    src = (LEGACY + "DEF est_valide(i) -> _retour = 1\n"
           "DEF f(n) -> i = 0 | %% CALL est_valide(i) == 1 -> i = i + 1"
           " | _retour = i\nCALL f(3) -> r\n! r")
    assert_parity(src)


class _FakeEditor:
    def __init__(self, code):
        self._code = code

    def get(self, _a, _b):
        return self._code


class _FakeIDE:
    def __init__(self, code):
        self.editor = _FakeEditor(code)

    def log(self, _msg, _lvl="info"):
        pass

    def update_vfs_list(self):
        pass


def _analyze(code, run_first=False):
    hote = U.HeadlessHost()
    moteur = U.UVIEngine(hote, U.InMemoryVFS())
    if run_first:
        moteur.run_sequence(code.splitlines())
    agent = U.IAAgent.__new__(U.IAAgent)
    agent.engine = moteur
    agent.ide = _FakeIDE(code)
    agent.vfs = U.InMemoryVFS()
    agent.speak_and_log = lambda _msg, _lvl="info": None
    return agent.analyze_editor_code()


@pytest.mark.xfail(strict=True, reason=(
    "analyze_editor_code avant exécution : faux avertissement sur le "
    "CALL top-level vers f pourtant définie dans le programme "
    "(engine.fonctions vide, DefNode non pré-collectés). Après "
    "exécution : plus d'avertissement."))
def test_analyze_no_false_warning_defined_call():
    code = (LEGACY + "DEF g(x) -> _retour = x * 2\n"
            "DEF f(n) -> i = 0 | %% i < n -> CALL g(i) -> d"
            " | _retour = d\nCALL f(3) -> r\n! r")
    assert _analyze(code) == []


@pytest.mark.xfail(strict=True, reason=(
    "analyze_editor_code ne descend pas dans DefNode/WhileNode : un "
    "CALL interne vers une fonction inconnue n'est JAMAIS signalé "
    "(faux négatif, inverse du 'faux avertissement sur CALL interne' "
    "inspecté ; seul le CALL top-level défini est faussement signalé)."))
def test_analyze_warns_unknown_internal_call():
    code = (LEGACY + "DEF f(n) -> i = 0 | %% i < n"
            " -> CALL inconnue(i) -> d | _retour = d\nCALL f(3) -> r")
    warnings = _analyze(code)
    assert any("inconnue" in w for w in warnings)


_GUARANTEED = ("@UVI\n"
               "DEF pas_boucle(i, acc) -> acc = acc + i | _retour = acc\n\n"
               "DEF somme_jusqua(n) -> i = 1 | acc = 0 | %% i <= n"
               " -> CALL pas_boucle(i, acc) -> acc | _retour = acc\n"
               "CALL somme_jusqua(4) -> r\n! r")


def test_guaranteed_pattern_verbatim_rejected_both():
    # RÉFUTÉ tel qu'écrit : @UVI seul = mode INDENT par défaut, les
    # pipes une ligne sont rejetés BLOCK_INLINE_SEPARATOR des deux
    # côtés (iso-rejet, pas iso-fonctionnel).
    tw, vm = run_both(_GUARANTEED)
    assert tw["code"] == vm["code"] == "BLOCK_INLINE_SEPARATOR"
    assert tw["sortie"] == vm["sortie"] == []


@pytest.mark.xfail(strict=True, reason=(
    "Patron 'garanti' en LEGACY : i n'est jamais incrémenté (corps "
    "WHILE = seul CALL, _retour après boucle) -- TW TOO_MANY_CALLS "
    "(5000 appels pas_boucle), VM INFINITE_LOOP (10000 tours) : ni "
    "somme retournée, ni codes en parité. n=0 seul retourne 0/0."))
def test_guaranteed_pattern_legacy_parity():
    assert_parity(_GUARANTEED.replace("@UVI\n", LEGACY))


def test_corrected_indent_pattern_parity():
    # Patron corrigé : corps WHILE indenté multi-instructions
    # (CALL + incrément), somme 1..4 = 10 des deux côtés.
    src = (HEADER + "DEF pas_boucle(i, acc) ->\n    _retour = acc + i\n"
           "DEF somme_jusqua(n) ->\n    i = 1\n    acc = 0\n"
           "    %% i <= n ->\n        CALL pas_boucle(i, acc) -> acc\n"
           "        i = i + 1\n    _retour = acc\n"
           "CALL somme_jusqua(4) -> r\n! r")
    tw, vm = assert_parity(src)
    assert tw["sortie"] == ["10"]


# ----------------------------------------------------------------------
# Blocage Axel passe 5 RUNAWAY (2026-12-21) -- 2 points à corriger
# avant codes d'erreur. Témoins reproduits CPU sur 8a2cd0e.
# ----------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason=(
    "Passe 5 point 1 (uvi_engine.py:6928/8777) : hors sous-ensemble "
    "mesuré (condition AND) et sans budget explicite, le tree-walker "
    "continue sans compteur global -- imbriqué 300x300 TW termine "
    "90000, VM RUNAWAY au plafond défaut 2_000_000. Avec budget "
    "explicite TW refuse INSTRUCTION_BUDGET_UNAVAILABLE."))
def test_runaway_outside_subset_default_budget_parity():
    src = (HEADER + "DEF compter(n) ->\n    i = 0\n    total = 0\n"
           "    %% i < n AND True ->\n        j = 0\n"
           "        %% j < n ->\n            total = total + 1\n"
           "            j = j + 1\n        i = i + 1\n"
           "    _retour = total\nCALL compter(300) -> r\n! r")
    tw, vm = run_both(src)
    assert tw["sortie"] == vm["sortie"]
    assert tw["code"] == vm["code"] == "RUNAWAY"
    assert tw["variables"] == vm["variables"]


@pytest.mark.xfail(strict=True, reason=(
    "Passe 5 point 2 (uvi_engine.py:6908/7381) : coût complet des "
    "arguments CALL décompté en bloc avant exécution -- budget 50, "
    "CALL f(1/0, 1+...+1 x40) donne TW RUNAWAY alors que la VM "
    "signale DIVISION_BY_ZERO en 6 pas. Compter au fil de "
    "l'exécution, pas en bloc anticipé."))
def test_runaway_call_args_counted_incrementally_parity():
    long_expr = "+".join(["1"] * 40)
    src = (HEADER + "DEF f(a, b) ->\n    t = 0\n    %% t < 1 ->\n"
           "        t = t + 1\n    _retour = a\n"
           f"CALL f(1 / 0, {long_expr}) -> r\n! r")
    hote = U.HeadlessHost()
    moteur = U.UVIEngine(hote, U.InMemoryVFS(), max_steps=50)
    moteur.run_sequence(src.splitlines())
    tw_code = moteur.last_errors[0].kind if moteur.last_errors else None
    vm = U.compile_and_run(src.splitlines(), U.UVIParser(U.UVILexer()),
                           U.UVIBytecodeCompilerV2(), vfs=U.InMemoryVFS(),
                           max_steps=50)
    assert tw_code == vm.trapped == "DIVISION_BY_ZERO"
    assert list(hote.sortie) == [str(x) for x in vm.output]
    assert dict(moteur.memoire) == dict(vm.variables)
