"""shion/bpe.py — Tokenizer BPE byte-level entraînable (Track B).

Adapté du design de karpathy/minbpe (MIT, Copyright (c) 2024 Andrej) :
boucle d'entraînement par comptage de paires adjacentes, fusion de la
paire la plus fréquente, encodage par rang de fusion croissant.
Réécrit pour Shion (ids spéciaux 256-259 compatibles tokenizer.py,
fusions à partir de 260, persistance JSON) — voir THIRD_PARTY_NOTICES.md.

Alternative au tokenizer octet historique (tokenizer.py, vocab 260) :
les fusions apprises sur un corpus raccourcissent les séquences (un mot
fréquent devient 1 jeton au lieu de N octets), ce qui rend la fenêtre
d'attention utile sur du texte réel plutôt que sur des fragments
d'octets. Le prix, assumé et documenté dans tokenizer.py, est une table
de fusions à distribuer avec le checkpoint.

Conventions d'identifiants, compatibles avec l'existant :
  0..255    octets bruts (comme tokenizer.py)
  256..259  BOS/EOS/PAD/UNK (mêmes valeurs que tokenizer.py)
  260+      fusions BPE, dans l'ordre d'apprentissage

Un modèle BPE a donc vocab_size = 260 + len(merges) et exige un
embedding de cette taille : c'est un choix de config explicite
(ShionConfig.tokenizer="bpe" + vocab_size ajusté), jamais un basculement
silencieux d'un checkpoint octet. Ce module est autonome et testé ;
il n'est pas encore branché sur les presets.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from .tokenizer import BOS, EOS, PAD, UNK

FIRST_MERGE_ID = 260
SPECIALS = {"<bos>": BOS, "<eos>": EOS, "<pad>": PAD, "<unk>": UNK}


class ByteBPE:
    """BPE sur octets : entraînement par comptage de paires adjacentes,
    encodage par application des fusions dans l'ordre appris."""

    def __init__(self, merges: Sequence[Tuple[int, int]] = ()):
        self.merges: List[Tuple[int, int]] = [tuple(m) for m in merges]
        self._rank: Dict[Tuple[int, int], int] = {
            pair: i for i, pair in enumerate(self.merges)}
        self._vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self._vocab[FIRST_MERGE_ID + i] = self._vocab[a] + self._vocab[b]
        # Cache d'encodage par ligne : les fusions apprises par train()
        # ne traversent jamais les sauts de ligne (comptage par ligne),
        # donc encoder ligne par ligne donne exactement les mêmes ids,
        # et les lignes gabarits du synthétique se répètent beaucoup.
        # Si une fusion importée contient un saut de ligne, on retombe
        # sur l'encodage global exact.
        self._line_cache: Dict[bytes, Tuple[int, ...]] = {}
        self._merges_cross_newline = any(
            b"\n" in self._vocab[FIRST_MERGE_ID + i]
            for i in range(len(self.merges)))

    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self.merges)

    def merges_sha256(self) -> str:
        """Empreinte canonique des fusions (ordre inclus).

        Déclarée dans le meta.json du checkpoint et dans l'état de
        reprise : un checkpoint BPE relu avec d'autres fusions produirait
        un texte silencieusement faux, donc le moteur refuse le
        désaccord au lieu de décoder n'importe quoi."""
        payload = json.dumps(
            {"format": "shion-byte-bpe-v1",
             "merges": [list(m) for m in self.merges]},
            separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    # -- entraînement ------------------------------------------------------
    @classmethod
    def train(cls, corpus, vocab_size: int, min_frequency: int = 2) -> "ByteBPE":
        """Apprend les fusions jusqu'à `vocab_size` jetons au total.

        `corpus` : str, bytes, ou itérable de str/bytes (un document par
        élément ; les paires ne traversent pas les frontières de
        document). Déterministe : à fréquence égale, la paire la plus
        petite (ordre lexicographique) gagne."""
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError("vocab_size doit être >= %d" % FIRST_MERGE_ID)
        if isinstance(corpus, (str, bytes)):
            corpus = [corpus]
        sequences: List[List[int]] = []
        for doc in corpus:
            raw = doc.encode("utf-8") if isinstance(doc, str) else bytes(doc)
            # Découpage par lignes : borne le coût du comptage et évite
            # des fusions qui traversent des paragraphes sans rapport.
            for line in raw.split(b"\n"):
                if len(line) > 1:
                    sequences.append(list(line))

        merges: List[Tuple[int, int]] = []
        next_id = FIRST_MERGE_ID
        while next_id < vocab_size:
            counts: Counter = Counter()
            for seq in sequences:
                counts.update(zip(seq, seq[1:]))
            if not counts:
                break
            (a, b), freq = max(counts.items(), key=lambda kv: (kv[1], tuple(-x for x in kv[0])))
            if freq < min_frequency:
                break
            merges.append((a, b))
            merged: List[List[int]] = []
            for seq in sequences:
                out, i = [], 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                        out.append(next_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                merged.append(out)
            sequences = merged
            next_id += 1
        return cls(merges)

    # -- encodage / décodage ----------------------------------------------
    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        if not self._merges_cross_newline and "\n" in text:
            ids: List[int] = []
            lines = text.encode("utf-8", errors="replace").split(b"\n")
            for index, line in enumerate(lines):
                if index:
                    ids.append(10)  # octet saut de ligne, jamais fusionné
                cached = self._line_cache.get(line)
                if cached is None:
                    cached = tuple(self._encode_bytes(line))
                    if len(self._line_cache) < 65536:
                        self._line_cache[line] = cached
                ids.extend(cached)
            if add_bos:
                ids = [BOS] + ids
            if add_eos:
                ids = ids + [EOS]
            return ids
        ids = self._encode_bytes(text.encode("utf-8", errors="replace"))
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def _encode_bytes(self, raw: bytes) -> List[int]:
        """Encodage exact par rang croissant, en O(n log n).

        Même sémantique que la boucle naïve historique (fusionner
        partout la paire applicable de rang le plus bas, recommencer) :
        liste doublement chaînée + tas des paires candidates par rang.
        À rang égal, les occurrences sont fusionnées de gauche à droite
        sans chevauchement, comme le balayage historique. Le coût
        quadratique de l'ancien encodage rendait l'encodage de 24k
        enregistrements prohibitif (~15 min mesurées)."""
        ids = list(raw)
        n = len(ids)
        if n <= 1:
            return ids
        prev_id = list(range(-1, n - 1))
        next_id = list(range(1, n + 1))
        next_id[-1] = -1
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            rank = self._rank.get((ids[i], ids[i + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, i))
        while heap:
            rank, i = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = next_id[i]
            if j == -1 or not alive[j]:
                continue
            if self._rank.get((ids[i], ids[j])) != rank:
                continue  # entrée périmée (voisin déjà fusionné)
            ids[i] = FIRST_MERGE_ID + rank
            alive[j] = False
            k = next_id[j]
            next_id[i] = k
            if k != -1:
                prev_id[k] = i
                new_rank = self._rank.get((ids[i], ids[k]))
                if new_rank is not None:
                    heapq.heappush(heap, (new_rank, i))
            h = prev_id[i]
            if h != -1:
                new_rank = self._rank.get((ids[h], ids[i]))
                if new_rank is not None:
                    heapq.heappush(heap, (new_rank, h))
        return [ids[i] for i in range(n) if alive[i]]
    def decode(self, ids: Iterable[int]) -> str:
        raw = b"".join(self._vocab.get(i, b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    # -- persistance --------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": "shion-byte-bpe-v1",
                       "merges": [list(m) for m in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "ByteBPE":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != "shion-byte-bpe-v1":
            raise ValueError("Format BPE inconnu : %r" % data.get("format"))
        return cls([tuple(m) for m in data["merges"]])
