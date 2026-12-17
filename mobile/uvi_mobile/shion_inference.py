"""Read the actual Shion decoder weights on Android without PyTorch or NumPy."""
from __future__ import annotations

import ctypes as C
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import re
from threading import RLock
import weakref

_BASE, _BOS, _RESPONSE, _EOS = 4, 1, 2, 3
_PARTS = re.compile(rb" ?[A-Za-z0-9_\x80-\xff]+|[^A-Za-z0-9_\x80-\xff]")
_MARGINS = {f"UVIMARGIN{i}".encode() for i in range(9)}


class PortableShion:
    """Bounded, greedy native inference; no networking or script execution."""

    def __init__(self, model_dir, library="libshion_mobile.so"):
        model_dir = Path(model_dir)
        with (model_dir / "metadata.json").open("rb") as file:
            raw = file.read(512_001)
        if len(raw) > 512_000:
            raise ValueError("Métadonnées Shion trop volumineuses.")
        meta = json.loads(raw)
        if meta.get("format", "shion-portable-f32-v1") != "shion-portable-f32-v1":
            raise ValueError("Format des poids Shion inconnu.")
        cfg = meta["config"]
        keys = ("vocab", "context", "width", "heads", "layers")
        if any(type(cfg[key]) is not int for key in keys):
            raise ValueError("Configuration Shion invalide.")
        self.vocab, self.context, self.width, self.heads, self.layers = (cfg[key] for key in keys)
        pieces = tuple(bytes.fromhex(x) for x in meta["pieces"])
        if (len(pieces) > 4000 or len(set(pieces)) != len(pieces)
                or any(not 2 <= len(p) <= 48 for p in pieces)
                or len(pieces) + _BASE + 256 != self.vocab):
            raise ValueError("Vocabulaire Shion invalide.")
        self.pieces = pieces
        self.lookup = {p: i for i, p in enumerate(pieces, _BASE + 256)}
        self.max_size = max(map(len, pieces), default=1)
        self.blocked = frozenset(i for p, i in self.lookup.items() if p in _MARGINS)
        self.metadata = meta
        model_path = model_dir / "weights.bin"
        if digest := meta.get("weights_sha256"):
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Empreinte des poids Shion invalide.")
            with model_path.open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError("Les poids Shion sont incomplets ou altérés.")

        self.lib = C.CDLL(os.fsdecode(os.fspath(library)))
        self.lib.shion_load.argtypes = [C.c_char_p] + [C.c_int] * 5
        self.lib.shion_load.restype = C.c_void_p
        self.lib.shion_step.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_float)]
        self.lib.shion_step.restype = C.c_int
        self.lib.shion_reset.argtypes = [C.c_void_p]
        self.lib.shion_reset.restype = None
        self.lib.shion_free.argtypes = [C.c_void_p]
        self.lib.shion_free.restype = None
        self.ptr = self.lib.shion_load(os.fsencode(model_path), *(cfg[key] for key in keys))
        if not self.ptr:
            raise ValueError("Impossible de charger les poids Shion.")
        self._release = weakref.finalize(self, self.lib.shion_free, self.ptr)
        self._logits = (C.c_float * self.vocab)()
        self._lock = RLock()

    def close(self):
        with self._lock:
            self.ptr = None
            self._release()

    def encode(self, text):
        output = []
        for word in _PARTS.findall(text.encode()):
            pos = 0
            while pos < len(word):
                for end in range(min(len(word), pos + self.max_size), pos + 1, -1):
                    token = self.lookup.get(word[pos:end])
                    if token is not None:
                        output.append(token)
                        pos = end
                        break
                else:
                    output.append(word[pos] + _BASE)
                    pos += 1
        return output

    def decode(self, ids):
        return b"".join(bytes((i - _BASE,)) if i < _BASE + 256 else self.pieces[i - _BASE - 256]
                        for i in ids if i >= _BASE).decode("utf-8", errors="replace")

    def reset(self):
        with self._lock:
            self.lib.shion_reset(self.ptr)

    def _step(self, token, logits):
        if self.lib.shion_step(self.ptr, token, self._logits if logits else None):
            raise ValueError("Fenêtre de contexte Shion dépassée.")

    def step(self, token, *, logits=True):
        """Raw incremental step, useful for numerical parity checks."""
        with self._lock:
            self._step(token, logits)
            return tuple(self._logits) if logits else None

    def generate(self, prompt, max_tokens=96):
        """Infer greedily; prompt must use the model's training template."""
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 24_000:
            raise ValueError("Consigne Shion hors limites.")
        budget = max(1, min(int(max_tokens), self.context // 2, 256))
        cap = self.context - budget - 2
        tokens = self.encode(prompt)
        if len(tokens) > cap:
            prefix = min(24, cap // 4)
            tokens = tokens[:prefix] + tokens[-(cap - prefix):]
        with self._lock:
            self.lib.shion_reset(self.ptr)
            for token in (_BOS, *tokens):
                self._step(token, False)
            answer, token = [], _RESPONSE
            for _ in range(budget):
                self._step(token, True)
                logits = self._logits
                token = max((i for i in range(_EOS, self.vocab)
                             if i not in self.blocked and math.isfinite(logits[i])),
                            key=logits.__getitem__, default=None)
                if token is None:
                    raise ValueError("La génération Shion a produit un état invalide.")
                if token == _EOS:
                    break
                answer.append(token)
            return self.decode(answer).strip("\n ")
