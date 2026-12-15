"""Private, byte-addressed buffers for a UVI VM invocation. No host addresses."""
import re

DEFAULT_ADMIN_BYTES = 64 * 1024
MAX_ADMIN_BYTES = 1024 * 1024
MAX_BUFFERS_PER_BLOCK = 128
ADMIN_OPS = frozenset({"ADMIN_ENTER", "ADMIN_EXIT", "MEM_ALLOC", "MEM_READ_U8", "MEM_WRITE_U8"})
_CONTROL_JUMPS = frozenset({"JUMP_ABS", "JUMP_IF_FALSE", "JUMP_IF_TRUE"})
_REGION_OPS = _CONTROL_JUMPS | {
    "PUSH_CONST", "LOAD", "STORE", "BINOP", "CMP", "UNARY_NOT", "UNARY_NEG",
    "MAKE_ARRAY", "POP", "LABEL", "HALT", "TRAP", "LOCAL_STORE", "LOCAL_LOAD",
    "PRINT", "INDEX", "LEN", "MODULE_GET",
}
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class AdminMemoryError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def is_buffer_name(name):
    return isinstance(name, str) and _NAME.fullmatch(name) is not None


def _invalid(message):
    raise AdminMemoryError("ADMIN_INVALID_BYTECODE", message)


def validate_admin_bytecode(instructions):
    """Check the memory extension and its region boundaries before any effect."""
    regions = []
    region = None
    saw_block = False
    for pc, instruction in enumerate(instructions):
        if not isinstance(instruction, dict) or type(instruction.get("opcode")) is not str:
            _invalid("Instruction VM mal formée.")
        op = instruction["opcode"]
        args = instruction.get("operands", ())
        if not isinstance(args, (list, tuple)):
            _invalid("Opérandes VM mal formés.")
        regions.append(region)
        if op == "ADMIN_ENTER":
            if region is not None or args:
                _invalid("Ouverture @admin mal formée ou imbriquée.")
            region = pc
            saw_block = True
        elif op == "ADMIN_EXIT":
            if region is None or args:
                _invalid("Fermeture @admin sans région valide.")
            region = None
        elif op in ADMIN_OPS:
            if region is None or len(args) != 1 or not is_buffer_name(args[0]):
                _invalid("Instruction MEM.* hors bloc ou nom de tampon invalide.")
        elif region is not None and op not in _REGION_OPS:
            # L’interpolation a besoin de TO_STR ; aucun autre service hôte
            # ne devient accessible à l’intérieur d’une région mémoire.
            if op != "CALL_BUILTIN" or tuple(args) != ("TO_STR", 1):
                _invalid("Instruction ou service non autorisé dans le bloc @admin.")
    if region is not None or not saw_block:
        _invalid("Région @admin incomplète.")

    for pc, instruction in enumerate(instructions):
        op = instruction["opcode"]
        args = instruction.get("operands", ())
        if op not in _CONTROL_JUMPS and op not in {"DEF_REG", "ROUTINE_REG"}:
            continue
        index = 2 if op == "DEF_REG" else 1 if op == "ROUTINE_REG" else 0
        if len(args) <= index:
            _invalid("Cible de contrôle manquante.")
        target = args[index]
        if type(target) is not int or not 0 <= target < len(regions):
            _invalid("Cible de contrôle invalide.")
        if regions[pc] != regions[target]:
            _invalid("Un saut ou un appel ne peut pas traverser une région @admin.")


class AdminMemory:
    """Named buffers only; names never resolve to UVI values or host objects."""

    def __init__(self, byte_budget):
        if type(byte_budget) is not int or not 1 <= byte_budget <= MAX_ADMIN_BYTES:
            raise ValueError(f"Budget @admin : entier entre 1 et {MAX_ADMIN_BYTES} octets.")
        self.remaining = byte_budget
        self._buffers = None

    def begin(self):
        if self._buffers is not None:
            _invalid("Une région @admin est déjà ouverte.")
        self._buffers = {}

    def close(self):
        if self._buffers is not None:
            self._buffers.clear()
            self._buffers = None

    def _active(self):
        if self._buffers is None:
            _invalid("Aucune région @admin active.")
        return self._buffers

    def alloc(self, name, size):
        buffers = self._active()
        if type(size) is not int or size < 1:
            raise AdminMemoryError("ADMIN_SIZE", "La taille doit être un entier strictement positif.")
        if name in buffers:
            raise AdminMemoryError("ADMIN_DUPLICATE", f"Tampon déjà déclaré : {name}.")
        if size > self.remaining or len(buffers) >= MAX_BUFFERS_PER_BLOCK:
            raise AdminMemoryError("ADMIN_QUOTA", "Quota mémoire @admin atteint.")
        buffers[name] = bytearray(size)
        self.remaining -= size

    def _at(self, name, offset):
        buf = self._active().get(name)
        if buf is None:
            raise AdminMemoryError("ADMIN_UNKNOWN_BUFFER", f"Tampon inconnu dans ce bloc : {name}.")
        if type(offset) is not int or not 0 <= offset < len(buf):
            raise AdminMemoryError("ADMIN_BOUNDS", "Offset hors du tampon ou non entier.")
        return buf

    def read_u8(self, name, offset):
        return self._at(name, offset)[offset]

    def write_u8(self, name, offset, value):
        buf = self._at(name, offset)
        if type(value) is not int or not 0 <= value <= 255:
            raise AdminMemoryError("ADMIN_BYTE", "Un octet doit être un entier entre 0 et 255.")
        buf[offset] = value
