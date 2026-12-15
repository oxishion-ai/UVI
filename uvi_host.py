"""Contrat d'exécution UVI indépendant de l'éditeur et des widgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


class UVIHost(Protocol):
    """Minimum commun ; les fonctions d'interface spécialisées sont facultatives."""

    def log(self, text: str, level: str = "info") -> None: ...

    def request_input(self, var_name: str) -> str: ...


class UVIStopSignal(Protocol):
    """Drapeau coopératif partagé, lu sans rappel Python à chaque opcode."""

    stop_requested: bool


@dataclass(frozen=True)
class UVITextPort:
    """Capacité injectée par l’hôte ; lecture et écriture sont indépendantes."""

    read: Callable[[], str | None] | None = None
    write: Callable[[str], None] | None = None

    def __post_init__(self):
        if any(callback is not None and not callable(callback)
               for callback in (self.read, self.write)):
            raise TypeError("Un port texte UVI attend des callbacks appelables.")


class UVIVFS(Protocol):
    """Stockage texte injecté ; résolution de paquets et chemins hors de ce noyau."""

    def list_files(self) -> list[str]: ...

    def read_file(self, filename: str) -> str | None: ...

    def write_file(self, filename: str, content: str) -> None: ...

    def delete_file(self, filename: str) -> bool: ...

    def exists(self, filename: str) -> bool: ...


def optional_host_method(host: UVIHost, name: str):
    """Une capacité absente ou non appelable n'est pas fournie par l'hôte."""
    method = getattr(host, name, None)
    return method if callable(method) else None


def vm_host_callbacks(host: UVIHost, *, stream_output: bool = True) -> dict[str, Any]:
    """Adapte une fois les capacités hôte à la VM, sans accorder de permission.

    Avec stream_output=False, l'appelant présente lui-même VMResult.output
    en fin d'exécution. En streaming, ne pas rejouer ce résultat en console.
    """
    def emit(value):
        host.log(str(value), "info")

    down = optional_host_method(host, "key_is_down")
    pressed = optional_host_method(host, "key_was_pressed")
    return {
        "print_fn": emit if stream_output else None,
        "input_fn": host.request_input,
        "draw_fn": optional_host_method(host, "canvas_draw"),
        "key_down_fn": down if pressed is not None else None,
        "key_pressed_fn": pressed if down is not None else None,
    }
