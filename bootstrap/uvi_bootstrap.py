"""Non-privileged bytecode packaging and bootstrap driver for UVI-B2.

Only seed() uses the Python frontend. compile_with() hands the entire source
to the UVI compiler in the VM. It only validates and packages its output.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from uvi_engine import UVIBytecodeCompilerV2, UVILexer, UVIParser, UVIVirtualMachine

COMPILER_SOURCE = Path(__file__).with_name("compiler.uvi")
MAX_SOURCE = 64 * 1024
MAX_INSTRUCTIONS = 20_000
RUN_ARGS = dict(max_steps=6_000_000, max_array_size=MAX_INSTRUCTIONS, max_string_length=MAX_SOURCE)
NO_ARGS = frozenset({"APPEND", "POP_ARRAY", "INDEX", "INDEX_SET", "LEN",
                     "POP", "PRINT", "HALT", "RET_ROUTINE", "RET", "UNARY_NEG", "UNARY_NOT"})
NAME_ARGS = frozenset({"LOAD", "STORE", "CALL_ROUTINE"})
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


def _operands(op, a, b, c, d, count):
    if op == "DEF_REG":
        if (_name(a) and type(b) is list and len(b) < MAX_INSTRUCTIONS
                and all(_name(param) for param in b) and len(set(b)) == len(b)
                and _bounded_int(c, count) and _bounded_int(d, MAX_INSTRUCTIONS)):
            return [a, b.copy(), c, {"n_params": len(b), "n_locals": d}]
        raise BootstrapError("Instruction émise invalide : DEF_REG.")
    if c != "" or d != "":
        raise BootstrapError(f"Instruction émise invalide : {op!r}.")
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


def package(variables: dict) -> dict:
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
        instructions.append({"opcode": op, "operands": _operands(op, a, b, c, d, count), "line": line})
    if instructions[-1]["opcode"] != "HALT":
        raise BootstrapError("HALT final manquant.")
    return {"bytecode_version": "1.0", "instructions": instructions}


def validate_image(image):
    if type(image) is not dict:
        raise BootstrapError("Image de compilateur invalide.")
    instructions = image.get("instructions")
    if type(instructions) is not list or not 1 <= len(instructions) <= MAX_INSTRUCTIONS:
        raise BootstrapError("Image de compilateur invalide.")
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
        elif len(data) > 2:
            raise BootstrapError("Opérandes d’image invalides.")
        padded = data + [""] * (4 - len(data))
        table["boot_ops"].append(op)
        for key, value in zip(("boot_a", "boot_b", "boot_c", "boot_d"), padded):
            table[key].append(value)
        table["boot_lines"].append(instruction.get("line"))
    validated = package(table)
    if validated != image:
        raise BootstrapError("Image de compilateur invalide.")
    return validated


def compile_with(compiler: dict, source: str) -> dict:
    if len(source.encode("utf-8")) > MAX_SOURCE:
        raise BootstrapError("Source UVI-B2 trop grande (64 Kio maximum).")
    available = True

    def input_source(name):
        nonlocal available
        if name != "source" or not available:
            raise BootstrapError("Le compilateur doit lire exactement une entrée : source.")
        available = False
        return source

    vm = UVIVirtualMachine(input_fn=input_source, **RUN_ARGS)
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
        if (len(diagnostic) != 2 or type(diagnostic[0]) is not str
                or not _bounded_int(diagnostic[1], MAX_SOURCE + 1)):
            raise BootstrapError("Diagnostic de compilation invalide.")
        raise BootstrapError(f"Ligne {diagnostic[1]} : {diagnostic[0]}.")
    if result.variables.get("boot_error"):
        raise BootstrapError(f"Ligne {result.variables.get('boot_line')} : {result.variables['boot_error']}.")
    if available or result.variables.get("boot_error") != "" or result.variables.get("boot_line") != 0:
        raise BootstrapError("Le compilateur UVI n’a pas signalé une compilation complète.")
    return package(result.variables)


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
    compile_cmd = mode.add_parser("compile", help="Compiler un source UVI-B2.")
    compile_cmd.add_argument("source", type=Path)
    compile_cmd.add_argument("--out", type=Path, required=True)
    compile_cmd.add_argument("--compiler", type=Path, help="Image C2 issue de verify (sans C0).")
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
            result = compile_with(compiler, options.source.read_text(encoding="utf-8"))
            options.out.write_bytes(canonical(result))
    except (BootstrapError, ValueError, TypeError, KeyError, OSError) as exc:
        cli.exit(1, f"UVI-B2 : {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
