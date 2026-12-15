"""Non-destructive UVI migration and editor execution contract."""
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.migrate_uvi import MigrationError, migrate
from uvi_engine import HeadlessHost, InMemoryVFS, UVILexer, UVIEngine, UVIParser, UVIBytecodeCompilerV2, compile_and_run
from uvi_syntax import editor_script_lines, has_syntax_directive

ROOT = Path(__file__).resolve().parents[1]
HEADER = "@UVI\n"
INDENT = "@UVI\n"


def vm_as_seen_by_editor(source, **options):
    return compile_and_run(editor_script_lines(source.splitlines()), UVIParser(UVILexer()),
                           UVIBytecodeCompilerV2(), vfs=InMemoryVFS(), **options)


def interp_as_seen_by_editor(source, input_fn=None):
    host = HeadlessHost(input_fn=input_fn)
    engine = UVIEngine(host, InMemoryVFS())
    engine.run_sequence(editor_script_lines(source.splitlines()))
    return host, engine


def test_exact_rendering_and_literal_separators():
    source = HEADER + '''# garder le commentaire
~ flag -> ! "a|b || c -> #d" | x = 1 || ! "non" # description
x = 5
'''
    expected = INDENT + '''# garder le commentaire
~ flag -> # description
    ! "a|b || c -> #d"
    x = 1
|| ->
    ! "non"
x = 5
'''
    assert migrate(source) == expected
    assert migrate(expected) == expected


@pytest.mark.parametrize(("body", "expected"), [
    ('''n = 0
% 3 -> n = n + 1 | ! n
%% n < 5 -> n = n + 1
~ n == 5 -> ! "oui" || ! "non"
''', ["1", "2", "3", "oui"]),
    ('''n = 2
*bump -> n = n + 1 | ! n
DEF double(x) -> tmp = x * 2 | _retour = tmp
*bump
CALL double(n) -> r
x = CALL double(r)
! x
''', ["3", "12"]),
    ('''TAB valeurs = 1, 2, 3
DEF calc(i) -> TAB.GET valeurs -> i -> _retour
CALL calc(1) -> x
STR.LEN "étoile" -> n
! x + n
''', ["8"]),
    ('''DEF f() -> ~ True -> ! "interne"
CALL f()
~ False -> ! "non" || ! "oui"
''', ["interne", "oui"]),
    ('''x = 0
% 3 -> x = x + 1 | ~ x == 2 -> @STOP | ! x
! "non"
''', ["1"]),
    ('''&save "note.txt" -> "a|b"
&load "note.txt" -> valeur
! valeur
&delete "note.txt"
''', ["a|b"]),
])
def test_headless_editor_contract_before_and_after(body, expected):
    legacy = HEADER + body
    converted = migrate(legacy)
    assert not has_syntax_directive(legacy.splitlines())
    assert converted.splitlines()[0] == "@UVI"
    first_vm, next_vm = vm_as_seen_by_editor(legacy.replace("@UVI\n", "@UVI\n@SYNTAX LEGACY\n", 1)), vm_as_seen_by_editor(converted)
    assert first_vm.trapped == next_vm.trapped is None
    assert first_vm.output == next_vm.output
    assert first_vm.variables == next_vm.variables
    first_host, first_engine = interp_as_seen_by_editor(legacy.replace("@UVI\n", "@UVI\n@SYNTAX LEGACY\n", 1))
    next_host, next_engine = interp_as_seen_by_editor(converted)
    assert not first_engine.error_flag and not next_engine.error_flag
    assert first_host.sortie == next_host.sortie == [str(x) for x in next_vm.output] == expected
    assert first_engine.memoire == next_engine.memoire


@pytest.mark.parametrize("filename,fragment", [
    ("UVI_Storage/demo_complet.uvi", False),
    ("UVI_Storage/test-script.uvi", False),
    ("UVI_Storage/.stdlib/math.uvi", True),
])
def test_real_repository_sources_are_migratable_without_executing_them(filename, fragment):
    path = ROOT / filename
    original = path.read_bytes()
    converted = migrate(original.decode("utf-8"), source_name=filename, fragment=fragment)
    assert converted.startswith(INDENT) and migrate(converted) == converted
    assert path.read_bytes() == original


@pytest.mark.parametrize(("source", "code", "line"), [
    ("! 1\n", "MIGRATE_SIGNATURE", 1),
    (HEADER + "@SYNTAX AUTRE\n! 1\n", "MIGRATE_DIRECTIVE", 2),
    (HEADER + '~ True -> ~ False -> ! 1 || ! 2\n', "MIGRATE_AMBIGUOUS", 2),
    (HEADER + '! 1 | ! 2\n', "MIGRATE_AMBIGUOUS", 2),
    (HEADER + '~ True -> ! 1 |\n', "MIGRATE_EMPTY_STATEMENT", 2),
    (HEADER + "DEF f() ->\n", "MIGRATE_EMPTY_BLOCK", 2),
    (HEADER + '# ligne 2\n! "non fermée\n', "MIGRATE_LEXEME", 3),
    (HEADER + "~ 1 -> ! 1\nx = 2#collé\n", "MIGRATE_AST_CHANGED", 3),
    (HEADER + "~ 1 -> ! 1\nx = 2 +\n", "MIGRATE_TARGET", 3),
    (HEADER + "inconnue\n", "MIGRATE_UNKNOWN", 2),
])
def test_unsafe_conversions_report_original_filename_and_line(source, code, line):
    with pytest.raises(MigrationError) as raised:
        migrate(source, source_name="original.uvi")
    diagnostic = raised.value.diagnostic
    assert (diagnostic.source_name, diagnostic.code, diagnostic.line) == ("original.uvi", code, line)


def test_crlf_and_already_indented_continuation_are_preserved():
    old = "@UVI\r\n~ 1 -> ! 2\r\n"
    indent = migrate(old)
    assert indent == "@UVI\r\n~ 1 ->\r\n    ! 2\r\n"
    existing = "@UVI\n@SYNTAX INDENT\n" + "x = (\n  1 + 2\n)\n"
    assert migrate(existing) == existing


def test_cli_check_copy_and_fail_closed(tmp_path):
    source, output = tmp_path / "source.uvi", tmp_path / "new.uvi"
    original = (HEADER + "~ 1 -> ! 2\n").encode()
    source.write_bytes(original)

    def cli(*args):
        return subprocess.run([sys.executable, "-m", "scripts.migrate_uvi", str(source), *map(str, args)],
                              cwd=ROOT, capture_output=True, timeout=30)

    check = cli("--check")
    assert check.returncode == 0 and not check.stdout and not output.exists()
    shown = cli()
    assert shown.stdout == migrate(original.decode()).encode()
    written = cli("-o", output)
    assert written.returncode == 0 and output.read_bytes() == shown.stdout
    assert cli("-o", output).returncode == 1
    assert cli("-o", source).returncode == 1
    assert source.read_bytes() == original and output.read_bytes() == shown.stdout
    bad_output = tmp_path / "bad.uvi"
    source.write_text(HEADER + "! 1 | ! 2", encoding="utf-8")
    denied = cli("-o", bad_output)
    assert denied.returncode == 1 and b"MIGRATE_AMBIGUOUS" in denied.stderr
    assert not bad_output.exists()


def test_migration_preserves_runtime_trap_and_preceding_effects():
    original = HEADER + 'x = 2\n! x\n~ True -> x = 1 / 0 | ! "jamais"\n'
    converted = migrate(original)
    for source in (original.replace("@UVI\n", "@UVI\n@SYNTAX LEGACY\n", 1), converted):
        host, engine = interp_as_seen_by_editor(source)
        vm = vm_as_seen_by_editor(source)
        assert host.sortie == [str(x) for x in vm.output] == ["2"]
        assert [error.kind for error in engine.last_errors] == [vm.trapped] == ["DIVISION_BY_ZERO"]
        assert engine.memoire["x"] == vm.variables["x"] == 2


def test_shipped_input_example_preserves_typed_unicode_variable():
    legacy = (ROOT / "UVI_Storage/test-script.uvi").read_text(encoding="utf-8")
    converted = migrate(legacy)
    for source in (legacy, converted):
        inputs = iter(["Noa", "20"])
        host, engine = interp_as_seen_by_editor(source, input_fn=lambda _: next(inputs))
        assert not engine.error_flag
        assert engine.memoire["âge"] == 20
        assert host.sortie[-1] == "ton nom est Noa et tu as 20 ans, bienvenue!"


def test_shipped_fragment_keeps_module_exports(tmp_path, monkeypatch):
    legacy = (ROOT / "UVI_Storage/.stdlib/math.uvi").read_text(encoding="utf-8")
    converted = migrate(legacy, fragment=True)
    module = tmp_path / "math.uvi"
    monkeypatch.chdir(tmp_path)
    for source in (legacy, converted):
        module.write_text(source, encoding="utf-8")
        caller = HEADER + 'MODULE "math.uvi" -> m\nCALL m::CARRE(6) -> x\n! x\n'
        host, engine = interp_as_seen_by_editor(caller)
        vm = vm_as_seen_by_editor(caller)
        assert not engine.error_flag and vm.trapped is None
        assert host.sortie == ["36"] and vm.output == [36]
        assert engine.modules["m"].exports == {"PI", "CARRE", "CUBE", "ABS", "MAX", "MIN"}
