"""Contrat du frontend indenté, sans dépendance de l'interface graphique."""
import pytest
import uvi_engine as U
from uvi_syntax import editor_script_lines, layout_events

from conftest import assert_engines_agree, new_parser, run_tw, run_vm


HEADER = "@UVI\n@SYNTAX INDENT\n"


def test_lexical_layout_and_real_line_numbers():
    lines = ["~ 1 ->", "    # commentaire", "    ! (", "  2 + 3)", '|| ->', '    ! "non"', "! 7"]
    events = list(layout_events(lines, U.UVILexer()))
    assert [event.kind for event in events] == [
        "NEWLINE", "INDENT", "NEWLINE", "DEDENT", "NEWLINE",
        "INDENT", "NEWLINE", "DEDENT", "NEWLINE", "EOF",
    ]
    assert [e.line for e in events if e.kind == "NEWLINE"] == [3, 5, 7, 8, 9]


def test_nested_else_and_dedent_to_multiple_levels():
    source = HEADER + '''x = 0
% 2 ->
    ~ x == 0 ->
        ~ False ->
            ! "impossible"
        || ->
            ! "interne"
    || ->
        ! "externe"
    x = x + 1
! x
'''
    host, _, _ = assert_engines_agree(source)
    assert host.sortie == ["interne", "externe", "2"]


def test_nested_def_and_shared_routine_scope():
    source = HEADER + '''n = 2
*inc ->
    n = n + 1
DEF calc(k) ->
    _retour = 0
    % k ->
        _retour = _retour + 1
*inc
CALL calc(n) -> r
! n
! r'''
    host, _, _ = assert_engines_agree(source)
    assert host.sortie == ["3", "3"]


def test_def_while_body_nested_and_comparison_operators():
    # Régression audit 20 déc. 2026 : le corps du WHILE doit
    # rester imbriqué dans la DEF (body non vide, instructions
    # dans la boucle, pas après), et > / < ne doivent pas être
    # remappés en == / !=.
    source = HEADER + '''DEF compte(n) ->
    tours = 0
    %% n > 0 ->
        tours = tours + 1
        n = n - 1
    _retour = tours
CALL compte(3) -> r
! r
! 3 > 2
! 3 < 2
! 2 == 2
! 2 != 2
'''
    parser = new_parser()
    definition = parser.parse_program(source.splitlines())[0]
    assert isinstance(definition, U.DefNode)
    loop = definition.body[1]
    assert isinstance(loop, U.WhileNode)
    assert loop.condition == "n > 0"
    assert [node.var for node in loop.body] == ["tours", "n"]
    assert definition.body[2].var == "_retour"
    host, _, _ = assert_engines_agree(source)
    assert host.sortie == ["3", "True", "False", "True", "False"]


def test_expression_continuation_comments_crlf_and_tight_arrow():
    source = HEADER + '''n = (2 +
  # le retrait n'ouvre pas de bloc
  3)
~ n == 5-># commentaire collé à la flèche
    ! "a|b || c -> #d"
'''
    host, _, _ = assert_engines_agree(source.replace("\n", "\r\n"))
    assert host.sortie == ["a|b || c -> #d"]


def test_header_with_an_operand_arrow_keeps_that_arrow():
    source = HEADER + '''TAB t = 1, 2
~ TAB.GET t -> 0 ->
    TAB.GET t -> 1 -> n
    ! n
'''
    parser = new_parser()
    condition = parser.parse_program(source.splitlines())[1]
    assert condition.condition == "TAB.GET t -> 0"
    assert condition.then_block[0].operands == ["t", "1", "n"]
    host, _, _ = assert_engines_agree(source)
    assert host.sortie == ["2"]


@pytest.mark.parametrize(("body", "line", "column", "hint"), [
    ("\t!1", 1, 1, "tabulation"),
    ("  !1", 1, 3, "quatre espaces"),
    ("    !1", 1, 5, "inattendue"),
    ("~ 1 ->\n    ! 1\n  ! 2", 3, 3, "aucun niveau"),
    ("~ 1 ->\n# commentaire\n! 1", 1, 5, "Corps attendu"),
    ("~ 1 ->", 1, 5, "Corps attendu"),
    ("|| ->\n    ! 1", 1, 1, "même niveau"),
    ("~ 1 ->\n    ! 1\n|| -> ! 2", 3, 1, "seulement"),
    ("~ 1 -> ! 1", 1, 8, "Termine"),
    ('! 1 | ! 2', 1, 5, "propre ligne"),
    ('! "non fermé', 1, 3, "non fermée"),
    ("! (1\n  + 2", 1, 3, "non refermée"),
    ("! 1)", 1, 4, "fermante"),
    ("DEF f(x, x) ->\n    ! 1", 1, 1, "qu’une fois"),
    ("DEF f(x,) ->\n    ! 1", 1, 1, "virgules"),
    ("@STOP 1", 1, 7, "aucun argument"),
    ("@system ->\n    ! 1", 1, 1, "inconnu"),
])
def test_positioned_layout_diagnostics(body, line, column, hint):
    with pytest.raises(U.UVISyntaxError) as caught:
        new_parser().parse_program((HEADER + body).splitlines(), source_name="cas.uvi")
    error = caught.value
    assert (error.line, error.column) == (line, column)
    assert f"cas.uvi:{line}:{column}" in str(error)
    assert hint in str(error)


@pytest.mark.parametrize("directive", ["@SYNTAX AUTRE", " @SYNTAX INDENT", "@SYNTAX INDENT # commentaire"])
def test_directive_typo_never_silently_falls_back(directive):
    with pytest.raises(U.UVISyntaxError, match=r":2:1"):
        new_parser().parse_program(["@UVI", directive, "! 1"])


def test_failed_parse_is_atomic_and_engine_can_run_next_script():
    host = U.HeadlessHost()
    engine = U.UVIEngine(host, U.InMemoryVFS())
    engine.run_sequence((HEADER + '! "ne doit pas être imprimé"\n~ 1 ->').splitlines())
    assert host.sortie == []
    error, = engine.last_errors
    assert (error.kind, error.line, error.column) == ("INDENT_SYNTAX", 2, 5)
    assert not engine.is_running
    engine.run_sequence((HEADER + '! "ok"').splitlines())
    assert host.sortie == ["ok"]


def test_legacy_opt_in_is_not_inferred_from_indent():
    lines = ["@UVI", "@SYNTAX LEGACY", "   ~ 1 -> ! 2 | ! 3"]
    assert editor_script_lines(lines) == lines
    host, _, _ = assert_engines_agree("\n".join(editor_script_lines(lines)))
    assert host.sortie == ["2", "3"]
    assert editor_script_lines(HEADER.splitlines()) == HEADER.splitlines()


def test_debug_pc_and_source_line_preserved():
    compiler = U.UVIBytecodeCompilerV2()
    source = HEADER + "~ 1 ->\n    ! 2"
    program = compiler.compile_program(new_parser().parse_program(source.splitlines()))
    printed, = (i for i in program["instructions"] if i["opcode"] == "PRINT")
    assert printed["line"] == 2


def test_indented_module_can_be_loaded_by_legacy_caller(tmp_path, monkeypatch):
    (tmp_path / "lib.uvi").write_text(
        HEADER + "DEF doubler(n) ->\n    _retour = n * 2\nEXPORT doubler\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    source = 'MODULE "lib.uvi" -> m\nCALL m::doubler(5) -> r\n! r'
    host, _, _ = assert_engines_agree(source)
    assert host.sortie == ["10"]


def test_indented_stop_unwinds_both_engines():
    source = HEADER + '% 3 ->\n    ~ 1 ->\n        @STOP\n    ! "non"\n! "non"\n'
    assert run_tw(source)[0].sortie == []
    assert run_vm(source).output == []


def test_empty_opt_in_and_comment_only_programs():
    assert new_parser().parse_program(HEADER.splitlines()) == []
    assert new_parser().parse_program((HEADER + "    # rien\n").splitlines()) == []


def test_calls_preserve_string_tokens_and_multiline_arguments():
    source = HEADER + '''DEF echo(x) ->
    _retour = x
CALL echo(
    'a(b|c)'  # la chaîne doit rester intacte
) -> r
s = CALL echo("d(e#f)")
! r
! s
'''
    host, _, _ = assert_engines_agree(source)
    assert host.sortie == ["a(b|c)", "d(e#f)"]


@pytest.mark.parametrize("line", ["CALL f(, 2)", "CALL f(2,)", "CALL f() -> 3", "CALL f(2) autre"])
def test_malformed_call_is_a_positioned_parse_error(line):
    with pytest.raises(U.UVISyntaxError) as caught:
        new_parser().parse_program((HEADER + line).splitlines())
    assert caught.value.line == 1
    assert caught.value.column > 1


def test_new_module_reports_its_own_diagnostic(tmp_path, monkeypatch):
    (tmp_path / "lib.uvi").write_text(HEADER + "~ 1 ->", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    source = 'MODULE "lib.uvi" -> m\n! "pas exécuté"'
    host, engine = run_tw(source)
    vm = run_vm(source)
    assert host.sortie == vm.output == []
    assert (engine.last_errors[0].line, engine.last_errors[0].column) == (1, 5)
    assert "lib.uvi" in engine.last_errors[0].message
    assert vm.trapped == "MODULE_COMPILE_ERROR"
    assert "lib.uvi:1:5" in vm.trap_message
