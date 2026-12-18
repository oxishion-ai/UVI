"""Encodage BPE rapide (tas + liste chaînée) == boucle naïve historique."""
import random

from shion.bpe import FIRST_MERGE_ID, ByteBPE


def _slow_encode(bpe, raw):
    ids = list(raw)
    while len(ids) > 1:
        best_rank, best_pair = None, None
        for pair in zip(ids, ids[1:]):
            rank = bpe._rank.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank, best_pair = rank, pair
        if best_pair is None:
            break
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
                out.append(FIRST_MERGE_ID + best_rank)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def test_heap_encode_matches_naive_on_trained_merges():
    corpus = [
        "Écris un programme UVI qui affiche les nombres pairs.",
        "DEF Cumuler(n) ->\n    _retour = n + precedent\n",
        "score = 41\nvies = 3\nnom = \"Nora\"\n",
        "aaaaaa bbbbbb aaaaaa",
    ] * 40
    bpe = ByteBPE.train(corpus, vocab_size=420)
    rng = random.Random(0)
    samples = [b"", b"a", b"aaaaaa",
               "Écris un programme UVI qui affiche les nombres pairs "
               "de 1 à 10.".encode("utf-8"),
               b"DEF Cumuler(n) -> _retour = n + precedent"]
    alphabet = b"abcde \xc3\xa9\xe2\x82\xac0123"
    for _ in range(300):
        samples.append(bytes(
            rng.choice(alphabet) for _ in range(rng.randint(0, 120))))
    for raw in samples:
        assert bpe._encode_bytes(raw) == _slow_encode(bpe, raw)
    # Round-trip texte complet, lignes multiples incluses.
    text = "\n".join(corpus[:4])
    assert bpe.decode(bpe.encode(text, add_bos=False)) == text
