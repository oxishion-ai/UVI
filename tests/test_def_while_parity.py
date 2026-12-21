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
