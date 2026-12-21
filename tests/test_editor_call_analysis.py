"""Static call hints must work before running an indented UVI script."""
from types import SimpleNamespace

from uvi_engine import HeadlessHost, IAAgent, InMemoryVFS, UVIEngine


def analyze(body, registered=()):
    host = HeadlessHost()
    engine = UVIEngine(host, InMemoryVFS())
    engine.fonctions.update(dict.fromkeys(registered, ([], [])))
    original = engine.fonctions.copy()
    agent = IAAgent.__new__(IAAgent)
    agent.engine = engine
    agent.ide = SimpleNamespace(
        editor=SimpleNamespace(get=lambda *_: "@UVI\n" + body),
        log=lambda *_: None,
    )
    agent.speak_and_log = lambda *_: None
    warnings = agent.analyze_editor_code()
    assert engine.fonctions == original
    assert host.sortie == [] and engine.memoire == {}
    return warnings


def test_script_definitions_resolve_before_first_execution():
    assert analyze("""DEF double(n) ->
    _retour = n * 2
DEF f(n) ->
    %% n > 0 ->
        CALL double(n) -> resultat
        n = n - 1
    _retour = resultat
CALL f(3) -> r
""") == []


def test_warns_about_direct_and_assigned_calls_in_nested_blocks():
    warnings = analyze("""DEF f(n) ->
    %% n > 0 ->
        ~ n == 1 ->
            CALL absente(n) -> r
        || ->
            r = CALL inconnue(n)
        n = n - 1
    _retour = r
CALL f(1) -> x
""")
    assert len(warnings) == 2
    assert "Ligne 4: CALL vers 'absente'" in warnings[0]
    assert "Ligne 6: CALL vers 'inconnue'" in warnings[1]


def test_top_level_call_is_not_hoisted():
    warnings = analyze("""CALL plus_tard(1) -> premier
DEF plus_tard(n) ->
    _retour = n
CALL plus_tard(1) -> second
""")
    assert len(warnings) == 1 and warnings[0].startswith("Ligne 1: CALL vers 'plus_tard'")


def test_deferred_body_can_recurse_and_reference_later_global_definition():
    assert analyze("""DEF f(n) ->
    ~ n > 0 ->
        CALL f(n - 1) -> r
    CALL suite(n) -> r
    _retour = r
DEF suite(n) ->
    _retour = n
CALL f(1) -> x
""") == []


def test_session_symbols_remain_visible():
    assert analyze("CALL session(2) -> r\n", registered=("session",)) == []


def test_does_not_confuse_sibling_branches_at_the_point_of_call():
    warnings = analyze("""~ condition ->
    DEF f(n) ->
        _retour = n
|| ->
    CALL f(1) -> r
""")
    assert len(warnings) == 1 and "CALL vers 'f'" in warnings[0]


def test_analysis_does_not_resolve_module_exports_as_local_functions():
    assert analyze('MODULE "math.uvi" -> math\nCALL math::double(2) -> r\n') == []
