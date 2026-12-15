"""Standard modules use the ordinary UVI MODULE / CALL path in both engines."""

import pytest

import uvi_engine as U


@pytest.fixture(params=["embedded", "registry"])
def vfs(request, tmp_path):
    if request.param == "embedded":
        return U.InMemoryVFS()
    store = U.VFSManager(str(tmp_path))
    store.package_registry = U.UVIPackageRegistry(store.storage_dir)
    store.package_registry.ensure_stdlib_installed(U.STDLIB_SOURCES)
    return store


def _run_both(source, vfs, *, indent=False, limits=U.DEFAULT_RESOURCE_LIMITS):
    lines = ["@UVI", *(["@SYNTAX INDENT"] if indent else []), *source.splitlines()]
    host = U.HeadlessHost()
    interpreter = U.UVIEngine(host, vfs, limits=limits)
    interpreter.run_sequence(lines)
    vm = U.compile_and_run(lines, U.UVIParser(U.UVILexer()), U.UVIBytecodeCompilerV2(),
                           vfs=vfs, limits=limits)
    return interpreter, host.sortie, vm


@pytest.mark.parametrize("indent", [False, True])
def test_text_unicode_and_portable_array_composition(vfs, indent):
    source = '''MODULE "std:text" -> txt
MODULE "std:array" -> arr
CALL txt::LOWER_TRIM(" ÉTÉ 🐘 ") -> bas
CALL txt::UPPER_TRIM(" Straße ") -> haut
CALL txt::SPLIT("été,,chat", ",") -> mots
CALL arr::REVERSE(mots) -> inverse
CALL arr::COPY(inverse) -> copie
TAB.SET copie -> 0 -> "FIN"
CALL txt::JOIN(inverse, "|") -> ligne
CALL txt::JOIN(copie, "|") -> autre
CALL arr::FIND(mots, "chat") -> ix
CALL arr::COUNT(mots, "") -> n
! bas
! haut
! ligne
! autre
! ix
! n'''
    engine, output, vm = _run_both(source, vfs, indent=indent)
    assert not engine.last_errors and vm.trapped is None
    assert output == list(map(str, vm.output)) == ["été 🐘", "STRASSE", "chat||été", "FIN||été", "2", "1"]
    for field in ("mots", "inverse", "copie"):
        assert engine.memoire[field] == vm.variables[field]
    assert vm.variables["mots"] == ["été", "", "chat"]
    assert vm.variables["copie"] == ["FIN", "", "été"]


def test_empty_arrays_unicode_codepoints_and_mathematics(vfs):
    engine, _, vm = _run_both('''MODULE "std:text"
MODULE "std:array"
MODULE "std:math"
TAB vide
CALL array::COPY(vide) -> clone
CALL array::REVERSE(vide) -> retour
CALL array::FIND(vide, 2) -> absente
CALL array::COUNT(vide, 2) -> zero
CALL text::SPLIT("é🐘", "") -> points
CALL text::SPLIT("", ",") -> champ_vide
CALL text::JOIN(vide, "-") -> vide_joint
CALL math::CARRE(6) -> carre''', vfs)
    assert not engine.last_errors and vm.trapped is None
    assert engine.memoire == vm.variables == {
        "vide": [], "clone": [], "retour": [], "absente": -1, "zero": 0,
        "points": ["e", "\u0301", "🐘"], "champ_vide": [""], "vide_joint": "", "carre": 36,
    }


def test_array_search_first_match_and_copy_at_limit(vfs):
    engine, _, vm = _run_both('''MODULE "std:array"
TAB t = 1, 2, 1
CALL array::FIND(t, 1) -> premier
CALL array::FIND(t, "1") -> absent
CALL array::COUNT(t, 1) -> total
CALL array::COPY(t) -> copie
CALL array::REVERSE(t) -> inverse''', vfs, limits=U.UVIResourceLimits(max_array_size=3))
    assert not engine.last_errors and vm.trapped is None
    assert engine.memoire == vm.variables
    assert vm.variables["premier"] == 0
    assert vm.variables["absent"] == -1
    assert vm.variables["total"] == 2
    assert vm.variables["copie"] == vm.variables["inverse"] == [1, 2, 1]


@pytest.mark.parametrize("statement,code", [
    ('CALL txt::SPLIT("a,b,c", ",") -> r', "ARRAY_FULL"),
    ('CALL txt::SPLIT("é🐘a", "") -> r', "ARRAY_FULL"),
    ('CALL txt::JOIN(2, ",") -> r', "NOT_A_ARRAY"),
    ('CALL arr::COPY("a") -> r', "NOT_A_ARRAY"),
    ('CALL arr::FIND("a", "a") -> r', "NOT_A_ARRAY"),
    ('CALL arr::COUNT(2, 2) -> r', "NOT_A_ARRAY"),
    ('CALL arr::REVERSE(2) -> r', "NOT_A_ARRAY"),
])
def test_stdlib_error_codes(vfs, statement, code):
    engine, output, vm = _run_both(
        f'MODULE "std:text" -> txt\nMODULE "std:array" -> arr\n{statement}\n! "non"',
        vfs, limits=U.UVIResourceLimits(max_array_size=2),
    )
    assert [err.kind for err in engine.last_errors] == [code]
    assert vm.trapped == code and output == vm.output == []


def test_module_embedded_loads_without_opening_a_file(monkeypatch):
    def no_file(*args, **kwargs):
        pytest.fail("Un module standard embarqué ne doit pas ouvrir de fichier")

    monkeypatch.setattr(U, "open", no_file, raising=False)
    engine, output, vm = _run_both('''MODULE "std:text" -> txt
MODULE "std:text" -> txt
CALL txt::LOWER_TRIM(" OK ") -> r
! r''', U.InMemoryVFS())
    assert not engine.last_errors and vm.trapped is None
    assert output == vm.output == ["ok"]
    assert engine.modules["txt"].source_path == "std:text"


def test_registry_takes_precedence_and_no_embedded_fallback(tmp_path):
    vfs = U.VFSManager(str(tmp_path))
    registry = vfs.package_registry = U.UVIPackageRegistry(vfs.storage_dir)
    stdlib = tmp_path / ".stdlib"
    stdlib.mkdir()
    own = stdlib / "text.uvi"
    override = 'DEF LOWER_TRIM(s) -> _retour = "local"\nEXPORT LOWER_TRIM\n'
    own.write_text(override, encoding="utf-8")
    registry.ensure_stdlib_installed(U.STDLIB_SOURCES)
    assert own.read_text(encoding="utf-8") == override
    engine, output, vm = _run_both('MODULE "std:text"\nCALL text::LOWER_TRIM(" UVI ") -> r\n! r', vfs)
    assert not engine.last_errors and vm.trapped is None
    assert output == vm.output == ["local"]

    own.unlink()
    engine, _, vm = _run_both('MODULE "std:text"', vfs)
    assert [err.kind for err in engine.last_errors] == [vm.trapped] == ["FILE_NOT_FOUND"]


@pytest.mark.parametrize("module", ["text", "array"])
def test_missing_std_module_does_not_load_plain_vfs_file(module):
    vfs = U.InMemoryVFS()
    vfs.write_file(module + "_local.uvi", '@UVI\n! "non"')
    engine, output, vm = _run_both(f'MODULE "std:{module}_local"', vfs)
    assert [err.kind for err in engine.last_errors] == [vm.trapped] == ["FILE_NOT_FOUND"]
    assert output == vm.output == []
