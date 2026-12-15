"""Non-privileged bytecode packaging and bootstrap driver for UVI-B5.

Only seed() uses the Python frontend. compile_with() hands the entire source
to the UVI compiler in the VM. It only validates and packages its output.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import uvi_memory
import uvi_syntax

from uvi_engine import (
    BytecodeError, InMemoryVFS, UVIBytecodeCompilerV2, UVILexer, UVIParser,
    UVIVirtualMachine, is_virtual_source_name,
)

COMPILER_SOURCE = Path(__file__).with_name("compiler.uvi")
MAX_SOURCE = 64 * 1024
MAX_INSTRUCTIONS = 20_000
MAX_VIRTUAL_SOURCES = 32
MAX_VIRTUAL_DEPTH = 16
MAX_VIRTUAL_BYTES = 256 * 1024
RUN_ARGS = dict(max_steps=6_000_000, max_call_depth=100,
                max_array_size=MAX_INSTRUCTIONS, max_string_length=MAX_SOURCE)
NO_ARGS = frozenset({"APPEND", "POP_ARRAY", "INDEX", "INDEX_SET", "LEN",
                     "POP", "PRINT", "HALT", "RET_ROUTINE", "RET", "UNARY_NEG", "UNARY_NOT"})
NAME_ARGS = frozenset({"LOAD", "STORE", "CALL_ROUTINE", "EXPORT_NAME"})
INTEGER_ARGS = frozenset({"LOCAL_LOAD", "LOCAL_STORE", "MAKE_ARRAY"})
JUMP_ARGS = frozenset({"JUMP_ABS", "JUMP_IF_FALSE", "JUMP_IF_TRUE"})
COMPARISONS = frozenset({"EQ", "NEQ", "LT", "LTE", "GT", "GTE"})
ARITHMETIC = frozenset({"ADD", "SUB", "MUL", "DIV", "MOD", "POW"})
BUILTINS = {
    "INPUT": 1, "STR_LEN": 1, "STR_NUM": 1, "STR_SPLIT": 2, "STR_CONTAINS": 2,
    "STR_SLICE": 3, "STR_REPLACE": 3,
}


class BootstrapError(Exception):
    """Invalid source, failed bootstrap VM, or invalid instruction envelope."""


class BootstrapSyntaxError(BootstrapError):
    """Structured source diagnostic emitted by the self-hosted compiler."""

    def __init__(self, diagnostic: uvi_syntax.SourceDiagnostic):
        self.diagnostic = diagnostic
        super().__init__(str(diagnostic))


def seed(source: str) -> dict:
    frontend = UVIParser(UVILexer())
    return UVIBytecodeCompilerV2().compile_program(frontend.parse_program(source.splitlines()))


def canonical(program: dict) -> bytes:
    return json.dumps(program, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _name(value):
    return isinstance(value, str) and value.isascii() and value.isidentifier()


def _bounded_int(value, limit):
    return type(value) is int and 0 <= value < limit


def _operands(op, a, b, c, d, count, allow_include, allow_admin):
    if op == "DEF_REG":
        if (_name(a) and type(b) is list and len(b) < MAX_INSTRUCTIONS
                and all(_name(param) for param in b) and len(set(b)) == len(b)
                and _bounded_int(c, count) and _bounded_int(d, MAX_INSTRUCTIONS)):
            return [a, b.copy(), c, {"n_params": len(b), "n_locals": d}]
        raise BootstrapError("Instruction émise invalide : DEF_REG.")
    if op == "CALL_MODULE_FUNC" and _name(a) and _name(b) and _bounded_int(c, MAX_INSTRUCTIONS) and d == "":
        return [a, b, c]
    if c != "" or d != "":
        raise BootstrapError(f"Instruction émise invalide : {op!r}.")
    if allow_admin and b == "":
        if op in {"ADMIN_ENTER", "ADMIN_EXIT"} and a == "":
            return []
        if op in {"MEM_ALLOC", "MEM_READ_U8", "MEM_WRITE_U8"} and uvi_memory.is_buffer_name(a):
            return [a]
    if op == "MODULE_GET" and _name(a) and _name(b):
        return [a, b]
    if op == "VFS_MODULE_LOAD" and (a == "" or _name(a)) and b == "":
        return [a]
    if op == "BOOT_INCLUDE" and allow_include and type(a) is str and b == "":
        return [a]
    if op == "CALL_FUNC" and _name(a) and _bounded_int(b, MAX_INSTRUCTIONS):
        return [a, b]
    if op in NO_ARGS and a == "" and b == "":
        return []
    if op == "PUSH_CONST" and b == "" and type(a) in {int, bool, str}:
        return [a]
    if op in NAME_ARGS and b == "" and _name(a):
        return [a]
    if op in INTEGER_ARGS and b == "" and _bounded_int(a, MAX_INSTRUCTIONS):
        return [a]
    if op in JUMP_ARGS and b == "" and _bounded_int(a, count):
        return [a]
    if op == "ROUTINE_REG" and _name(a) and _bounded_int(b, count):
        return [a, b]
    if op == "CALL_BUILTIN" and type(a) is str and type(b) is int and BUILTINS.get(a) == b:
        return [a, b]
    if op == "CMP" and type(a) is str and a in COMPARISONS and b == "":
        return [a]
    if op == "BINOP" and type(a) is str and a in ARITHMETIC and b == "":
        return [a]
    if op == "TRAP" and a == "INFINITE_LOOP" and b == "":
        return [a]
    raise BootstrapError(f"Instruction émise invalide : {op!r}.")


def _program(instructions):
    program = {"bytecode_version": "1.0", "instructions": instructions}
    if any(ins["opcode"] in uvi_memory.ADMIN_OPS for ins in instructions):
        try:
            uvi_memory.validate_admin_bytecode(instructions)
        except uvi_memory.AdminMemoryError as exc:
            raise BootstrapError(f"{exc.code} : {exc}") from exc
        # Un marqueur de format, pas une autorisation d’exécution.
        program["requires_admin_memory"] = True
    return program


def package(variables: dict, *, allow_include=False, allow_admin=False) -> dict:
    """The UVI compiler determines opcodes, values, resolved PC targets and lines."""
    names = ("boot_ops", "boot_a", "boot_b", "boot_c", "boot_d", "boot_lines")
    columns = [variables.get(name) for name in names]
    # Les images B0 déjà publiées n’émettent que deux colonnes d’opérandes.
    if "boot_c" not in variables and "boot_d" not in variables and type(columns[0]) is list:
        old_count = len(columns[0])
        if 1 <= old_count <= MAX_INSTRUCTIONS:
            columns[3:5] = [[""] * old_count, [""] * old_count]
    if any(type(column) is not list for column in columns):
        raise BootstrapError("Il manque les tableaux d’instructions du compilateur.")
    count = len(columns[0])
    if not 1 <= count <= MAX_INSTRUCTIONS or any(len(column) != count for column in columns):
        raise BootstrapError("Les tableaux d’instructions n’ont pas la même taille.")
    instructions = []
    for op, a, b, c, d, line in zip(*columns):
        if type(op) is not str or type(line) is not int or not 0 <= line <= MAX_SOURCE:
            raise BootstrapError("Opcode ou position source émis invalide.")
        operands = _operands(op, a, b, c, d, count, allow_include, allow_admin)
        instructions.append({"opcode": op, "operands": operands, "line": line})
    if instructions[-1]["opcode"] != "HALT":
        raise BootstrapError("HALT final manquant.")
    return _program(instructions)


def validate_image(image, *, allow_admin=False):
    """Check a compiler image (default) or program envelope, never grant rights."""
    if type(image) is not dict:
        raise BootstrapError("Image de compilateur invalide.")
    instructions = image.get("instructions")
    if type(instructions) is not list or not 1 <= len(instructions) <= MAX_INSTRUCTIONS:
        raise BootstrapError("Image de compilateur invalide.")
    if "requires_admin_memory" in image and (
            not allow_admin or image["requires_admin_memory"] is not True):
        raise BootstrapError("Extension @admin invalide pour cette image.")
    if image.get("bytecode_version") != "1.0":
        raise BootstrapError("Version de l’image de compilateur invalide.")
    table = {key: [] for key in ("boot_ops", "boot_a", "boot_b", "boot_c", "boot_d", "boot_lines")}
    for instruction in instructions:
        if type(instruction) is not dict:
            raise BootstrapError("Instruction d’image invalide.")
        data = instruction.get("operands")
        op = instruction.get("opcode")
        if type(data) is not list:
            raise BootstrapError("Opérandes d’image invalides.")
        if op == "DEF_REG":
            if len(data) != 4 or type(data[1]) is not list or type(data[3]) is not dict:
                raise BootstrapError("Opérandes DEF_REG d’image invalides.")
            meta = data[3]
            if (set(meta) != {"n_params", "n_locals"} or type(meta["n_params"]) is not int
                    or meta["n_params"] != len(data[1])):
                raise BootstrapError("Métadonnées DEF_REG d’image invalides.")
            data = [*data[:3], meta["n_locals"]]
        elif len(data) > (3 if op == "CALL_MODULE_FUNC" else 2):
            raise BootstrapError("Opérandes d’image invalides.")
        padded = data + [""] * (4 - len(data))
        table["boot_ops"].append(op)
        for key, value in zip(("boot_a", "boot_b", "boot_c", "boot_d"), padded):
            table[key].append(value)
        table["boot_lines"].append(instruction.get("line"))
    validated = package(table, allow_admin=allow_admin)
    if validated != image:
        raise BootstrapError("Image de compilateur invalide.")
    return validated


def _source_size(source: str) -> int:
    try:
        return len(source.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise BootstrapError("Source UVI non encodable en UTF-8.") from exc


def _compile_unit(compiler: dict, source: str, *, root=False, source_name="<script>") -> dict:
    if _source_size(source) > MAX_SOURCE:
        raise BootstrapError("Source UVI-B5 trop grande (64 Kio maximum).")
    available = True

    def input_source(name):
        nonlocal available
        if name != "source" or not available:
            raise BootstrapError("Le compilateur doit lire exactement une entrée : source.")
        available = False
        return source

    # Le compilateur ne charge jamais de module pendant sa propre exécution.
    vm = UVIVirtualMachine(input_fn=input_source, **RUN_ARGS,
                           virtual_source_compiler=_no_compiler_modules)
    try:
        result = vm.run(compiler)
    except (IndexError, TypeError, ValueError, KeyError) as exc:
        raise BootstrapError("État invalide pendant l’exécution du compilateur.") from exc
    if result.trapped is not None:
        raise BootstrapError(f"VM du compilateur : {result.trapped} ({result.trap_message}).")
    diagnostic = result.variables.get("boot_diagnostic", [])
    if type(diagnostic) is not list:
        raise BootstrapError("Diagnostic de compilation invalide.")
    if diagnostic:
        if len(diagnostic) == 4:
            code, line, column, end_column = diagnostic
            if (not isinstance(code, str) or code not in uvi_syntax.LAYOUT_MESSAGES
                    or not _bounded_int(line, MAX_SOURCE + 1) or line == 0
                    or not _bounded_int(column, MAX_SOURCE + 1) or column == 0
                    or not _bounded_int(end_column, MAX_SOURCE + 2)
                    or (end_column != 0 and end_column <= column)):
                raise BootstrapError("Diagnostic de disposition invalide.")
            raise BootstrapSyntaxError(uvi_syntax.layout_diagnostic(
                code, line, column, end_column or None, source_name=source_name
            ))
        if (len(diagnostic) != 2 or type(diagnostic[0]) is not str
                or not _bounded_int(diagnostic[1], MAX_SOURCE + 1)):
            raise BootstrapError("Diagnostic de compilation invalide.")
        raise BootstrapError(f"Ligne {diagnostic[1]} : {diagnostic[0]}.")
    if result.variables.get("boot_error"):
        raise BootstrapError(f"Ligne {result.variables.get('boot_line')} : {result.variables['boot_error']}.")
    if available or result.variables.get("boot_error") != "" or result.variables.get("boot_line") != 0:
        raise BootstrapError("Le compilateur UVI n’a pas signalé une compilation complète.")
    program = package(result.variables, allow_include=True, allow_admin=True)
    if not root and program.get("requires_admin_memory"):
        raise BootstrapError("@admin doit être déclaré dans la source principale, pas dans une dépendance VFS.")
    return program


def _no_compiler_modules(name, source):
    raise BytecodeError("Chargement de modules interdit pendant la compilation.")


class _VirtualSources:
    """Budget partagé entre le chargement des modules et leurs inclusions."""
    def __init__(self, compiler, vfs):
        self.compiler = compiler
        self.vfs = vfs if vfs is not None else InMemoryVFS()
        self.units = {}
        self.source_bytes = 0

    def unit(self, name, source=None):
        if not is_virtual_source_name(name):
            raise BootstrapError(f"Nom de source VFS invalide : {name!r}.")
        if name in self.units:
            previous, program = self.units[name]
            if source is not None and source != previous:
                raise BootstrapError(f"La source VFS {name!r} a changé durant cette session.")
            return program
        if source is None:
            source = self.vfs.read_file(name)
        if type(source) is not str:
            raise BootstrapError(f"Source VFS {name!r} introuvable.")
        size = _source_size(source)
        if (len(self.units) >= MAX_VIRTUAL_SOURCES
                or self.source_bytes + size > MAX_VIRTUAL_BYTES):
            raise BootstrapError("Budget global de sources VFS dépassé.")
        self.source_bytes += size
        try:
            program = _compile_unit(self.compiler, source, source_name=name)
        except BootstrapSyntaxError:
            raise
        except BootstrapError as exc:
            raise BootstrapError(f"{name} : {exc}") from exc
        self.units[name] = (source, program)
        return program

    def module(self, name, content):
        try:
            return self.link(self.unit(name, content), root_name=name)
        except BootstrapError as exc:
            raise BytecodeError(str(exc)) from exc

    def link(self, program, *, root_name=None):
        """Inline top-level imports; relocate only bytecode addresses and slots."""
        # Entrées de relocation : chaque unité conserve sa table PC privée.
        records = []
        seen = set()
        active = {root_name} if root_name is not None else set()
        slots = 0

        def append_unit(unit, name, include=False):
            nonlocal slots
            instructions = unit["instructions"]
            pcs = []
            offset = slots
            last = len(instructions) - 1
            slots += max((ins["operands"][0] + 1 for ins in instructions
                          if ins["opcode"] in {"LOCAL_LOAD", "LOCAL_STORE"}), default=0)
            if slots >= MAX_INSTRUCTIONS:
                raise BootstrapError("Trop de slots temporaires après les inclusions VFS.")
            for idx, ins in enumerate(instructions):
                op, args = ins["opcode"], ins["operands"]
                pcs.append(len(records))
                if op == "BOOT_INCLUDE":
                    target, = args
                    location = f"{name + ':' if name else ''}{ins['line']}"
                    if target in active:
                        raise BootstrapError(f"Ligne {location} : import circulaire de {target!r}.")
                    if target in seen:
                        raise BootstrapError(f"Ligne {location} : import répété de {target!r}.")
                    if len(active) >= MAX_VIRTUAL_DEPTH:
                        raise BootstrapError(f"Ligne {location} : imports VFS trop imbriqués.")
                    active.add(target)
                    seen.add(target)
                    try:
                        append_unit(self.unit(target), target, include=True)
                    finally:
                        active.remove(target)
                elif not include or idx != last:
                    if len(records) >= MAX_INSTRUCTIONS:
                        raise BootstrapError("Trop d’instructions après les inclusions VFS.")
                    records.append((ins, pcs, offset))

        append_unit(program, root_name)
        result = []
        for original, pcs, offset in records:
            op = original["opcode"]
            args = original["operands"].copy()
            if op in JUMP_ARGS:
                args[0] = pcs[args[0]]
            elif op == "ROUTINE_REG":
                args[1] = pcs[args[1]]
            elif op == "DEF_REG":
                args[2] = pcs[args[2]]
                if args[3]["n_locals"]:
                    args[3] = {**args[3], "n_locals": args[3]["n_locals"] + offset}
            elif op in {"LOCAL_LOAD", "LOCAL_STORE"}:
                args[0] += offset
            result.append({**original, "operands": args})
        return _program(result)


def compile_with(compiler: dict, source: str, *, vfs=None, source_name="<script>") -> dict:
    unit = _compile_unit(compiler, source, root=True, source_name=source_name)
    if not any(i["opcode"] == "BOOT_INCLUDE" for i in unit["instructions"]):
        return unit
    return _VirtualSources(compiler, vfs).link(unit)


def run_with(compiler: dict, program: dict, *, vfs=None, **vm_options):
    """Run B3 bytecode with no implicit filesystem resolver or Python frontend."""
    validated = validate_image(program, allow_admin=True)
    sources = _VirtualSources(compiler, vfs)
    vm = UVIVirtualMachine(vfs=sources.vfs, virtual_source_compiler=sources.module, **vm_options)
    return vm.run(validated)


def _manifest(path):
    vfs = InMemoryVFS()
    if path is not None:
        # Le manifeste est fourni explicitement par l’hôte ; aucune entrée
        # ne référence un chemin réel. La marge couvre les échappements JSON.
        cap = MAX_VIRTUAL_BYTES * 8
        with path.open("rb") as stream:
            data = stream.read(cap + 1)
        if len(data) > cap:
            raise BootstrapError("Manifeste VFS trop grand.")
        sources = json.loads(data)
        if (type(sources) is not dict or len(sources) > MAX_VIRTUAL_SOURCES
                or any(not is_virtual_source_name(k) or type(v) is not str for k, v in sources.items())):
            raise BootstrapError("Le manifeste VFS doit associer des noms simples à des sources UVI.")
        if sum(_source_size(v) for v in sources.values()) > MAX_VIRTUAL_BYTES:
            raise BootstrapError("Budget global de sources VFS dépassé.")
        for name, source in sources.items():
            vfs.write_file(name, source)
    return vfs


def verify(compiler_source: str):
    c1 = seed(compiler_source)
    c2 = compile_with(c1, compiler_source)
    c3 = compile_with(c2, compiler_source)
    if canonical(c2) != canonical(c3):
        raise BootstrapError("Les générations C2 et C3 ne sont pas identiques.")
    return c2, c3


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="command", required=True)
    check = mode.add_parser("verify", help="Vérifier C0 → C1 → C2 → C3.")
    check.add_argument("--out", type=Path, help="Enregistrer le compilateur C2 vérifié.")
    compile_cmd = mode.add_parser("compile", help="Compiler un source UVI-B5.")
    compile_cmd.add_argument("source", type=Path)
    compile_cmd.add_argument("--out", type=Path, required=True)
    run_cmd = mode.add_parser("run", help="Exécuter le bytecode avec des modules VFS.")
    run_cmd.add_argument("program", type=Path)
    run_cmd.add_argument("--allow-admin-memory", action="store_true",
                         help="Autoriser les tampons @admin pour cette exécution seulement.")
    for command in (compile_cmd, run_cmd):
        command.add_argument("--compiler", type=Path, help="Image C2 issue de verify (sans C0).")
        command.add_argument("--vfs", type=Path, help="Manifeste JSON nom de source → texte UVI.")
    options = cli.parse_args(argv)
    try:
        if options.command == "verify":
            c2, _ = verify(COMPILER_SOURCE.read_text(encoding="utf-8"))
            data = canonical(c2)
            if options.out is not None:
                options.out.write_bytes(data)
            print(f"C2 == C3 : {len(c2['instructions'])} instructions, SHA-256 {sha256(data).hexdigest()}")
        else:
            if options.compiler is None:
                compiler = seed(COMPILER_SOURCE.read_text(encoding="utf-8"))
            else:
                compiler = validate_image(json.loads(options.compiler.read_text(encoding="utf-8")))
            vfs = _manifest(options.vfs)
            if options.command == "compile":
                result = compile_with(compiler, options.source.read_text(encoding="utf-8"),
                                      vfs=vfs, source_name=str(options.source))
                options.out.write_bytes(canonical(result))
            else:
                program = json.loads(options.program.read_text(encoding="utf-8"))
                result = run_with(compiler, program, vfs=vfs, print_fn=print,
                                  admin_memory_authorized=options.allow_admin_memory)
                if result.trapped:
                    raise BootstrapError(f"{result.trapped} : {result.trap_message}")
    except (BootstrapError, ValueError, TypeError, KeyError, OSError) as exc:
        cli.exit(1, f"UVI-B5 : {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
