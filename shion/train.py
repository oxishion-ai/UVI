"""shion/train.py — Pipeline d'entraînement "Zero-Budget" : micro-batching
+ délestage disque de l'état de l'optimiseur, sur CPU, sans framework de
deep learning.

CE QUE "MICRO-BATCHING" VEUT DIRE ICI, CONCRÈTEMENT (voir
docs/SHION_ARCHITECTURE.md §4.2) : au lieu de calculer le gradient d'un
grand lot de séquences EN UNE FOIS (ce qui exige de garder toutes leurs
activations intermédiaires en RAM simultanément), on traite les séquences
UNE PAR UNE (model.forward_loss / model.backward, qui n'opèrent QUE sur une
séquence à la fois -- voir leur docstring), et on ACCUMULE les gradients
dans un dict avant d'appliquer un seul pas d'optimiseur tous les
`grad_accum_steps` micro-lots. Le résultat mathématique est identique à un
vrai batch (la moyenne des gradients), le coût mémoire de pointe est celui
d'UNE séquence, pas de `grad_accum_steps` séquences.

BATCH EXPLICITE (Track B, lot vitesse, opt-in --batch-size, défaut 1) :
avec batch_size=B > 1, chaque micro-lot est un vrai lot (B, seq_len)
calculé en un seul forward/backward batché (model.py, axe B) au lieu de B
séquences une par une. La perte est normalisée par B*seq_len, donc le
gradient du lot est EXACTEMENT la moyenne des gradients par séquence --
le même résultat mathématique que l'accumulation, avec des matmuls B fois
plus grands (BLAS sature enfin) et un coût d'optimiseur/clipping amorti
sur B séquences. Les deux mécanismes se composent : un pas d'optimiseur
moyenne batch_size * grad_accum_steps séquences. batch_size=1 (défaut)
garde le chemin historique à l'identique, y compris le tirage aléatoire
des fenêtres. Le prix du batch est la mémoire d'activations, multipliée
par B (voir le benchmark du lot vitesse pour le choix sur 7 Go).

COMPLETION-ONLY (Track B, opt-in --completion-only / completion_only=True,
dataset_jsonl uniquement) : au lieu de fenêtres aléatoires dans un flux
concaténé (perte sur le prompt, sur les frontières entre enregistrements,
séquences commençant au milieu d'une réponse), chaque enregistrement est
UNE séquence alignée : préfixe prompt encodé EXACTEMENT comme l'inférence
(BOS + "Q: ...\nR:", sans espace final), complétion " réponse\n\n" + EOS
encodée séparément (frontière BPE sûre, voir encode_completion_example),
perte masquée sur le prompt et le padding, supervisée uniquement sur la
complétion + EOS. Les enregistrements plus longs que seq_len sont ÉCARTÉS
et comptés, jamais tronqués. Perte normalisée en moyenne par
enregistrement puis sur le lot (model.cross_entropy_loss) ; la perte de
validation completion-only n'est PAS comparable à l'ancienne perte
tous-jetons. Défaut désactivé : chemin historique inchangé.

CE QUE "DÉLESTAGE DISQUE" VEUT DIRE ICI : l'état de l'optimiseur Adam (deux
tableaux de la taille du modèle, m et v) est le plus gros consommateur de
RAM de l'entraînement après les paramètres eux-mêmes -- deux fois la
taille du modèle, en FP32, jamais quantifiable sans casser la convergence.
OffloadedAdam les garde en `numpy.memmap` (fichiers sur disque mappés en
mémoire virtuelle) plutôt qu'en tableaux RAM classiques : le système
d'exploitation ne garde en RAM que les pages RÉELLEMENT touchées à chaque
pas, et peut en évincer d'autres sous pression mémoire -- exactement le
"swap intelligent" demandé, mais délégué à un mécanisme du noyau déjà
correct et rapide plutôt que réimplémenté à la main.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Dict, Iterator, List, Optional, Tuple

from .backend import GPU, to_numpy, xp as np

from . import tokenizer
from .config import ShionConfig
from .memory import save_checkpoint
from .model import backward, forward_loss, init_params


class OffloadedAdam:
    """Adam standard (Kingma & Ba, 2014). Sur CPU (NumPy) : m/v délestés sur
    disque via mmap, comportement HISTORIQUE inchangé. Sur GPU (CuPy) : m/v
    restent de simples tableaux en VRAM, SANS délestage disque.

    Formules canoniques, sans variation -- ce module doit rester un exemple
    d'entraînement CORRECT, pas un terrain d'expérimentation d'optimiseur.

    POURQUOI PAS de délestage sur GPU aussi : le délestage existe pour
    contourner une RAM HÔTE limitée sur un poste CPU frugal -- la ressource
    contrainte sur GPU est la VRAM, pas la RAM, et memmap ne mappe QUE de la
    mémoire hôte (aucun sens à y délester de la VRAM). Pour Shion-Micro
    (~14M paramètres), m+v tiennent en ~110 Mo -- négligeable même sur un
    T4 (16 Go) : le délestage n'apporterait ici qu'une latence disque
    inutile, sans le moindre bénéfice mémoire."""

    def __init__(self, param_shapes: Dict[str, tuple], state_dir: str,
                 lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self._memmapped = not GPU
        if self._memmapped:
            os.makedirs(state_dir, exist_ok=True)
            import numpy as _np  # np.memmap est spécifiquement NumPy, jamais CuPy
            for name, shape in param_shapes.items():
                self.m[name] = _np.memmap(os.path.join(state_dir, "m_%s.dat" % _safe_name(name)),
                                          dtype=_np.float32, mode="w+", shape=shape)
                self.v[name] = _np.memmap(os.path.join(state_dir, "v_%s.dat" % _safe_name(name)),
                                          dtype=_np.float32, mode="w+", shape=shape)
                self.m[name][:] = 0.0
                self.v[name][:] = 0.0
        else:
            for name, shape in param_shapes.items():
                self.m[name] = np.zeros(shape, dtype=np.float32)
                self.v[name] = np.zeros(shape, dtype=np.float32)

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        bias1 = 1.0 - self.beta1 ** self.t
        bias2 = 1.0 - self.beta2 ** self.t
        for name, g in grads.items():
            m, v = self.m[name], self.v[name]
            # Mêmes opérations élément par élément que la formule
            # canonique (résultat bit à bit identique), mais en place :
            # l'optimiseur touche tous les paramètres à chaque pas, et
            # les temporaires de la forme naïve coûtaient ~1/3 du pas
            # d'entraînement Micro mesuré (lot vitesse Track B).
            buf = g * (1.0 - self.beta1)
            m *= self.beta1
            m += buf
            buf = g * g
            buf *= (1.0 - self.beta2)
            v *= self.beta2
            v += buf
            m_hat = m / bias1
            denom = v / bias2
            np.sqrt(denom, out=denom)
            denom += self.eps
            m_hat *= self.lr
            m_hat /= denom
            params[name] -= m_hat

    def flush(self) -> None:
        if not self._memmapped:
            return  # rien à vidanger sur disque : m/v vivent en VRAM/RAM classique
        for arr in list(self.m.values()) + list(self.v.values()):
            arr.flush()


def _safe_name(name: str) -> str:
    return name.replace(".", "_")

# --- Tokenizer BPE / données synthétiques (Track B) -------------------------
#
# Le chemin historique reste le tokenizer octet (vocab 260) sur texte
# brut. Le chemin BPE est opt-in par la config (tokenizer="bpe") ou par
# --tokenizer bpe : le vocabulaire vient alors des fusions, jamais d'un
# nombre tapé à la main, et l'empreinte des fusions est déclarée dans le
# checkpoint et l'état de reprise.

def resolve_tokenizer(config: ShionConfig, tokenizer_kind: Optional[str] = None,
                      merges_path: Optional[str] = None):
    """Résout (config effective, encodeur, fusions|None).

    - byte : vocab 260 obligatoire, comportement historique inchangé.
    - bpe : `merges_path` obligatoire ; vocab_size = vocabulaire des
      fusions ; l'empreinte des fusions entre dans la config effective
      (donc dans meta.json et l'état de reprise)."""
    from dataclasses import replace
    kind = tokenizer_kind or getattr(config, "tokenizer", "byte")
    if kind == "byte":
        if merges_path:
            raise ValueError("--merges n'a de sens qu'avec --tokenizer bpe.")
        if config.vocab_size != tokenizer.VOCAB_SIZE:
            raise ValueError(
                "Tokenizer octet : vocab_size doit valoir %d, config=%d."
                % (tokenizer.VOCAB_SIZE, config.vocab_size))
        cfg = replace(config, tokenizer="byte", tokenizer_merges_sha256="")
        return cfg, (lambda text: tokenizer.encode(
            text, add_bos=True, add_eos=True)), None
    if kind == "bpe":
        if not merges_path:
            raise ValueError(
                "Tokenizer BPE : --merges <bpe_merges.json> est obligatoire "
                "(le vocabulaire vient des fusions).")
        from .bpe import ByteBPE
        bpe = ByteBPE.load(merges_path)
        cfg = replace(config, tokenizer="bpe", vocab_size=bpe.vocab_size,
                      tokenizer_merges_sha256=bpe.merges_sha256())
        return cfg, (lambda text: bpe.encode(
            text, add_bos=True, add_eos=True)), bpe
    raise ValueError("Tokenizer inconnu : %r (byte|bpe)." % kind)


def _record_user_assistant(record: dict) -> Tuple[str, str]:
    user = assistant = ""
    for message in record.get("messages", []):
        if message.get("role") == "user":
            user = message.get("content", "")
        elif message.get("role") == "assistant":
            assistant = message.get("content", "")
    if not user or not assistant:
        raise ValueError(
            "Enregistrement sans user/assistant : %r" % record.get("id"))
    return user.strip(), assistant.strip()


def format_record_text(record: dict) -> str:
    """Format d'entraînement d'un enregistrement synthétique.

    Même gabarit que l'inférence (engine.chat : "Q: ...\nR: ...") pour
    que le modèle voie à l'entraînement exactement la structure qu'on
    lui présentera en génération. Le system prompt, identique pour les
    4 000 exemples, est exclu : il ne porterait aucun signal et
    mangerait la fenêtre."""
    user, assistant = _record_user_assistant(record)
    return "Q: %s\nR: %s\n\n" % (user, assistant)


def completion_prompt_text(user: str) -> str:
    """Préfixe prompt EXACT de l'inférence (engine.chat, historique
    vide) : "Q: {prompt}\\nR:" -- SANS espace final. Le premier jeton
    généré par le moteur est donc celui qui suit "R:", et
    l'entraînement completion-only supervise exactement ce jeton."""
    return "Q: %s\nR:" % user.strip()


def completion_suffix_text(assistant: str) -> str:
    """Suffixe supervisé : " {réponse}\\n\\n" (l'espace de tête est
    celui du gabarit historique "R: {réponse}\\n\\n", le double saut de
    ligne est le séparateur de tours que engine.chat coupe aussi via
    "\\nQ:"). EOS est ajouté après, en jeton supervisé : le modèle
    apprend à s'arrêter, pas seulement à répondre."""
    return " %s\n\n" % assistant.strip()


def load_synthetic_jsonl(path: str) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError("Dataset synthétique vide : %s" % path)
    return records


def regenerate_synthetic_dataset(path: str, seed: int = 20261220,
                                 eval_tasks_path: Optional[str] = None
                                 ) -> List[dict]:
    """Régénère le JSONL synthétique v7 (déterministe, graine v2 (20261220, 16 000 exemples)).

    Import paresseux de shion_data : le cœur shion/ ne dépend pas du
    pipeline de données, seul ce chemin explicite l'utilise. Si le
    fichier public d'évaluation (PR #3) est fourni, la disjonction par
    empreintes est réappliquée à la génération."""
    from shion_data.synthetic import generate_dataset, load_eval_digests, \
        write_jsonl
    from pathlib import Path
    prompt_hashes, output_hashes = set(), set()
    if eval_tasks_path and os.path.isfile(eval_tasks_path):
        prompt_hashes, output_hashes, _n = load_eval_digests(eval_tasks_path)
    records, _stats = generate_dataset(
        seed=seed, eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    write_jsonl(records, Path(path))
    return records


def split_records(records: List[dict], val_fraction: float = 0.1,
                  seed: int = 0):
    """Partage train/val DISJOINT au niveau enregistrement.

    Mélange déterministe par empreinte de l'id (stable d'un run à
    l'autre, indépendant de l'ordre du fichier) : aucun exemple ne peut
    se retrouver des deux côtés, contrairement à une tranche contiguë
    d'un flux de jetons concaténés."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction hors [0,1) : %r" % val_fraction)
    ordered = sorted(
        records,
        key=lambda r: hashlib.sha256(
            ("%d:%s" % (seed, r.get("id", ""))).encode("utf-8")
        ).hexdigest())
    n_val = int(round(len(ordered) * val_fraction))
    if val_fraction > 0:
        n_val = max(1, n_val)
    return ordered[n_val:], ordered[:n_val]


def encode_records(records: List[dict], encode) -> np.ndarray:
    ids: List[int] = []
    for record in records:
        ids.extend(encode(format_record_text(record)))
    return np.array(ids, dtype=np.int64)


# --- Completion-only : un enregistrement = une séquence alignée -----------
#
# Frontière BPE : encode(prompt + complétion) en un bloc peut fusionner
# des jetons à cheval sur "R:" + " réponse" (ex. une fusion ": " ou
# "R: "), produisant un préfixe prompt DIFFÉRENT de celui que le moteur
# encode à l'inférence (BOS + "Q: ...\nR:", rien après). On encode donc
# prompt et complétion SÉPARÉMENT et on concatène les ids :
#   prompt_ids     = [BOS] + encode_raw("Q: {user}\nR:")
#   completion_ids = encode_raw(" {assistant}\n\n") + [EOS]
# Le préfixe d'entraînement est alors, jeton pour jeton, celui de
# l'inférence ; le décodage de la concaténation redonne exactement
# format_record_text (testé), même si la tokenisation diffère de
# l'encodage en un bloc à la frontière -- c'est le prix, assumé, de
# l'alignement exact avec la génération. Le tokenizer octet n'a pas ce
# problème (1 octet = 1 jeton) mais suit le même chemin.

def _raw_encoder(bpe):
    """Encodeur texte -> ids SANS BOS/EOS (ajoutés explicitement par
    encode_completion_example), pour le tokenizer résolu."""
    if bpe is not None:
        return lambda text: bpe.encode(text, add_bos=False, add_eos=False)
    return lambda text: tokenizer.encode(text, add_bos=False, add_eos=False)


def encode_completion_example(record: dict, encode_raw, seq_len: int):
    """Un enregistrement -> (ids, targets, loss_mask), chacun (seq_len,).

    ids/targets : séquence complète décalée d'un cran, paddée à droite
    avec PAD jusqu'à seq_len (positions RoPE des vrais jetons inchangées,
    0 = BOS comme à l'inférence ; le padding causal ne peut pas être vu
    par les positions réelles). loss_mask (float32) aligné sur targets :
    1 sur les jetons de complétion (espace de tête, réponse, "\\n\\n",
    EOS), 0 sur le prompt et le padding. Le premier jeton supervisé est
    prédit depuis la position du dernier jeton du prompt ("R:") :
    exactement le premier jeton généré par engine.chat.

    Retourne None si l'enregistrement ne tient pas dans seq_len
    (len(prompt)+len(complétion)-1 > seq_len) : JAMAIS de troncature --
    un prompt tronqué sans sa complétion, ou une complétion sans EOS,
    enseignerait un comportement faux. L'appelant compte les écartés et
    augmente seq_len (192/256) si besoin."""
    user, assistant = _record_user_assistant(record)
    prompt_ids = [tokenizer.BOS] + list(
        encode_raw(completion_prompt_text(user)))
    completion_ids = list(
        encode_raw(completion_suffix_text(assistant))) + [tokenizer.EOS]
    full = prompt_ids + completion_ids
    if len(full) - 1 > seq_len:
        return None
    ids = np.full(seq_len, tokenizer.PAD, dtype=np.int64)
    targets = np.full(seq_len, tokenizer.PAD, dtype=np.int64)
    mask = np.zeros(seq_len, dtype=np.float32)
    ids[:len(full) - 1] = full[:-1]
    targets[:len(full) - 1] = full[1:]
    # Cibles supervisées : celles dont l'index dans `full` est dans la
    # complétion, soit les len(completion_ids) dernières positions réelles.
    mask[len(prompt_ids) - 1:len(full) - 1] = 1.0
    return ids, targets, mask


def build_completion_examples(records: List[dict], encode_raw, seq_len: int):
    """Encode tous les enregistrements qui tiennent dans seq_len.

    Retourne (examples, stats) : examples = (ids, targets, loss_mask)
    empilés (N, seq_len) -- N peut valoir 0 -- et stats = dict avec
    records/kept/skipped_too_long, prompt_tokens et completion_tokens
    (jetons supervisés, EOS inclus) sur les exemples gardés, real_tokens
    (positions non-padding), et max_seq_len_needed (plus grand seq_len
    qui garderait TOUS les enregistrements, écartés inclus).
    Chaque texte n'est encodé qu'UNE fois (prompt et complétion
    séparément, frontière BPE préservée) : à 24k enregistrements,
    ré-encoder pour mesurer puis construire doublait le coût BPE."""
    ids_all = np.full((len(records), seq_len), tokenizer.PAD, dtype=np.int64)
    targets_all = np.full((len(records), seq_len), tokenizer.PAD,
                          dtype=np.int64)
    mask_all = np.zeros((len(records), seq_len), dtype=np.float32)
    kept = skipped = 0
    prompt_tokens = completion_tokens = real_tokens = 0
    max_needed = 0
    for record in records:
        user, assistant = _record_user_assistant(record)
        prompt_ids = [tokenizer.BOS] + list(
            encode_raw(completion_prompt_text(user)))
        completion_ids = list(
            encode_raw(completion_suffix_text(assistant))) + [tokenizer.EOS]
        full = prompt_ids + completion_ids
        max_needed = max(max_needed, len(full) - 1)
        if len(full) - 1 > seq_len:
            skipped += 1
            continue
        ids_all[kept, :len(full) - 1] = full[:-1]
        targets_all[kept, :len(full) - 1] = full[1:]
        mask_all[kept, len(prompt_ids) - 1:len(full) - 1] = 1.0
        kept += 1
        prompt_tokens += len(prompt_ids)
        completion_tokens += len(completion_ids)
        real_tokens += len(full) - 1
    examples = (ids_all[:kept], targets_all[:kept], mask_all[:kept])
    stats = {"records": len(records), "kept": kept,
             "skipped_too_long": skipped,
             "prompt_tokens": prompt_tokens,
             "completion_tokens": completion_tokens,
             "real_tokens": real_tokens,
             "max_seq_len_needed": max_needed}
    return examples, stats

def _completion_lengths(mask_all) -> np.ndarray:
    """Longueur réelle (dernier jeton supervisé inclus) par exemple."""
    if len(mask_all) == 0:
        return np.zeros(0, dtype=np.int64)
    supervised = mask_all > 0
    # Premier True depuis la droite ; 0 si aucun jeton supervisé.
    from_right = np.argmax(supervised[:, ::-1], axis=1)
    return np.where(supervised.any(axis=1),
                    mask_all.shape[1] - from_right, 0).astype(np.int64)

def iter_completion_batches(examples, steps: int,
                            rng: np.random.Generator, batch_size: int,
                            length_bucket: bool = False,
                            epoch_sampling: bool = False
                            ) -> Iterator[Tuple[np.ndarray, np.ndarray,
                                                np.ndarray]]:
    """`steps` lots d'enregistrements tirés uniformément AVEC remise
    (même esprit que les fenêtres aléatoires historiques, mais l'unité
    tirée est un enregistrement aligné, jamais un bout de flux).

    batch_size=1 : ids/targets/mask (seq_len,) -- chemin 1D historique.
    batch_size>1 : (B, seq_len). La perte batchée étant la moyenne par
    enregistrement (model.cross_entropy_loss), l'accumulation de
    gradients moyenne exactement les enregistrements tirés.

    `length_bucket=True` (opt-in) : tirages par pools triés par longueur
    réelle puis lots de longueurs homogènes, tronqués à la plus grande
    longueur réelle du lot (le padding causal masqué ne contribue ni à
    la perte ni aux positions réelles). Même distribution marginale
    d'enregistrements, beaucoup moins de positions de padding quand
    seq_len doit couvrir les enregistrements longs (320)."""
    ids_all, targets_all, mask_all = examples
    n = len(ids_all)
    if n == 0:
        raise ValueError("iter_completion_batches : aucun exemple.")
    if epoch_sampling:
        # Époques complètes SANS remise (priorité Axel 18 déc. : voir
        # tout le dataset, exemples contrastifs inclus, plusieurs fois,
        # au lieu d'un tirage avec remise qui s'arrête à mi-parcours).
        # Chaque époque = permutation de tous les enregistrements ;
        # bucketing par longueur dans des pools de la permutation pour
        # garder des lots homogènes sans casser la couverture exacte.
        lengths = _completion_lengths(mask_all)
        produced = 0
        while produced < steps:
            perm = rng.permutation(n)
            if length_bucket:
                chunks = []
                pool_size = batch_size * 32
                for start in range(0, n, pool_size):
                    pool = perm[start:start + pool_size]
                    pool = pool[np.argsort(lengths[pool], kind="stable")]
                    chunks.extend(pool[i:i + batch_size]
                                  for i in range(0, len(pool), batch_size))
                order = rng.permutation(len(chunks))
                epoch_chunks = [chunks[int(i)] for i in order]
            else:
                epoch_chunks = [perm[i:i + batch_size]
                                for i in range(0, n, batch_size)]
            for idx in epoch_chunks:
                if produced >= steps:
                    break
                if length_bucket:
                    width = int(lengths[idx].max())
                    if batch_size == 1:
                        i = int(idx[0])
                        yield ids_all[i, :width], targets_all[i, :width], \
                            mask_all[i, :width]
                    else:
                        yield (ids_all[idx, :width],
                               targets_all[idx, :width],
                               mask_all[idx, :width])
                elif batch_size == 1:
                    i = int(idx[0])
                    yield ids_all[i], targets_all[i], mask_all[i]
                else:
                    yield ids_all[idx], targets_all[idx], mask_all[idx]
                produced += 1
        return
    if not length_bucket:
        for _ in range(steps):
            idx = rng.integers(0, n, size=batch_size)
            if batch_size == 1:
                i = int(idx[0])
                yield ids_all[i], targets_all[i], mask_all[i]
            else:
                yield ids_all[idx], targets_all[idx], mask_all[idx]
        return
    lengths = _completion_lengths(mask_all)
    produced = 0
    while produced < steps:
        pool = rng.integers(0, n, size=batch_size * 32)
        pool = pool[np.argsort(lengths[pool], kind="stable")]
        chunks = [pool[i:i + batch_size]
                  for i in range(0, len(pool), batch_size)]
        order = rng.permutation(len(chunks))
        for chunk_index in order:
            if produced >= steps:
                break
            idx = chunks[int(chunk_index)]
            width = int(lengths[idx].max())
            if batch_size == 1:
                i = int(idx[0])
                yield ids_all[i, :width], targets_all[i, :width], \
                    mask_all[i, :width]
            else:
                yield (ids_all[idx, :width], targets_all[idx, :width],
                       mask_all[idx, :width])
            produced += 1


def _evaluate_completion_loss(params, config, examples, max_records: int,
                              batch_size: int = 1):
    """Perte completion-only déterministe : moyenne par enregistrement
    (sémantique model.cross_entropy_loss) sur les `max_records` premiers
    exemples de validation -- toujours les MÊMES d'un pas à l'autre
    (split_records a déjà mélangé par empreinte, donc un sous-ensemble
    aléatoire mais fixe), ce qui rend les valeurs comparables entre pas
    et entre runs à seq_len/tokenizer/masque identiques. Elle n'est PAS
    comparable à l'ancienne perte tous-jetons sur fenêtres concaténées.
    max_records <= 0 : tous les exemples de validation."""
    ids_all, targets_all, mask_all = examples
    n = len(ids_all)
    if max_records and max_records > 0:
        n = min(n, max_records)
    if n == 0:
        raise ValueError("_evaluate_completion_loss : aucun exemple.")
    chunk = max(1, batch_size)
    total, count = 0.0, 0
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        width = int(_completion_lengths(mask_all[i:j]).max())
        loss, _dlogits, _cache = forward_loss(
            params, config, ids_all[i:j, :width],
            targets_all[i:j, :width], loss_mask=mask_all[i:j, :width])
        total += float(loss) * (j - i)  # perte du lot = moyenne/record
        count += j - i
    return total / count


def iter_microbatches(corpus_ids: np.ndarray, seq_len: int, steps: int,
                       rng: np.random.Generator) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Un micro-lot = UNE séquence de `seq_len` jetons découpée aléatoirement
    dans le corpus, plus sa cible (même séquence décalée d'un cran) -- voir
    la docstring du module pour pourquoi une séquence à la fois."""
    n = len(corpus_ids)
    assert n > seq_len + 1, "corpus trop court pour seq_len=%d" % seq_len
    for _ in range(steps):
        start = int(rng.integers(0, n - seq_len - 1))
        chunk = corpus_ids[start:start + seq_len + 1]
        yield chunk[:-1], chunk[1:]


def iter_batches(corpus_ids: np.ndarray, seq_len: int, steps: int,
                 rng: np.random.Generator,
                 batch_size: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """`steps` lots de `batch_size` séquences : ids/cibles (B, seq_len).

    Chaque ligne est une fenêtre aléatoire indépendante du corpus (même
    distribution que iter_microbatches, tirages groupés) et sa cible
    décalée d'un cran. Le gradient moyen du lot (perte normalisée par
    B*seq_len, voir model.cross_entropy_loss) égale la moyenne des
    gradients des B séquences prises une par une."""
    n = len(corpus_ids)
    assert n > seq_len + 1, "corpus trop court pour seq_len=%d" % seq_len
    offsets = np.arange(seq_len + 1)
    for _ in range(steps):
        starts = rng.integers(0, n - seq_len - 1, size=batch_size)
        chunk = corpus_ids[starts[:, None] + offsets[None, :]]
        yield chunk[:, :-1], chunk[:, 1:]


def zero_like_params(params: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {name: np.zeros_like(arr) for name, arr in params.items()}


def lr_at_step(step: int, total_steps: int, base_lr: float,
               warmup_steps: int = 0, min_lr_ratio: float = 0.1) -> float:
    """Warmup linéaire puis décroissance cosinus vers base_lr*min_lr_ratio.

    Adapté de get_lr() de karpathy/nanoGPT (MIT, Copyright (c) 2022
    Andrej Karpathy) ; voir THIRD_PARTY_NOTICES.md.

    `step` est le numéro du pas d'optimiseur (1-indexé). Sans warmup et
    avec min_lr_ratio=1, on retrouve le LR constant historique."""
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def clip_grads(grads: Dict[str, np.ndarray], max_norm: float) -> float:
    """Clippe la norme globale (tous tenseurs confondus) à max_norm.

    Retourne la norme AVANT clipping (diagnostic). max_norm<=0 désactive."""
    total = math.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads.values()))
    if max_norm > 0 and total > max_norm:
        scale = max_norm / total
        for name in grads:
            grads[name] = grads[name] * scale
    return total


def _evaluate_loss(params, config, corpus_ids, seq_len, batches, seed,
                   batch_size: int = 1):
    """Perte moyenne sur des fenêtres déterministes du corpus donné
    (validation : aucun gradient, graine fixe pour comparer les pas).

    `batches` compte des SÉQUENCES ; avec batch_size > 1 elles sont
    évaluées par lots (mêmes fenêtres tirées, même moyenne -- seule la
    forme du calcul change). batch_size=1 garde le chemin historique."""
    rng = np.random.default_rng(seed)
    windows = list(iter_microbatches(corpus_ids, seq_len, batches, rng))
    if batch_size <= 1:
        losses = [float(forward_loss(params, config, ids, targets)[0])
                  for ids, targets in windows]
        return sum(losses) / len(losses)
    total, count = 0.0, 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        ids = np.stack([w[0] for w in chunk])
        targets = np.stack([w[1] for w in chunk])
        loss, _dlogits, _cache = forward_loss(params, config, ids, targets)
        total += float(loss) * len(chunk)
        count += len(chunk)
    return total / count


def _dataset_fingerprint(dataset_jsonl, val_dataset_jsonl=None):
    """SHA-256 des octets du dataset (train + val externe)."""
    if not dataset_jsonl:
        return ""
    import hashlib
    digest = hashlib.sha256()
    for path in (dataset_jsonl, val_dataset_jsonl):
        if path and os.path.isfile(path):
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _save_training_state(path, params, opt, step, config, batch_size: int = 1,
                         completion_only: bool = False,
                         dataset_sha256: str = ""):
    """État EXACT de reprise (paramètres FP32 + moments Adam + pas),
    distinct du checkpoint quantifié de déploiement : reprendre depuis
    l'INT4 perdrait la précision et l'état de l'optimiseur."""
    import numpy as _np
    arrays = {"step": _np.array([step]), "opt_t": _np.array([opt.t])}
    for name, arr in params.items():
        arrays["param::" + name] = to_numpy(arr).astype(_np.float32)
        arrays["m::" + name] = to_numpy(opt.m[name]).astype(_np.float32)
        arrays["v::" + name] = to_numpy(opt.v[name]).astype(_np.float32)
    meta = {"name": config.name, "vocab_size": config.vocab_size,
            "d_model": config.d_model, "n_layer": config.n_layer,
            "use_rope": bool(getattr(config, "use_rope", False)),
            "tokenizer": str(getattr(config, "tokenizer", "byte")),
            "tokenizer_merges_sha256": str(
                getattr(config, "tokenizer_merges_sha256", "")),
            # Traçabilité seulement : batch_size est un hyperparamètre
            # d'entraînement, pas du modèle -- la reprise avec un autre
            # batch_size est licite (même moyenne de gradients) et le
            # chargeur ne le contrôle donc pas. Idem completion_only :
            # reprendre un état tous-jetons en completion-only (ou
            # l'inverse) est un choix d'entraînement licite, tracé ici.
            "batch_size": int(batch_size),
            "completion_only": bool(completion_only),
            "dataset_sha256": str(dataset_sha256)}
    arrays["meta_json"] = _np.array([json.dumps(meta)])
    tmp = path + ".tmp.npz"
    _np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _load_training_state(path, params, opt, config,
                         resume_mode=None,
                         dataset_sha256: str = "") -> int:
    # Mode de reprise explicite (revue Ylan PR #12, 6422481057) :
    # "phase" = transition déclarée vers un nouveau corpus (v5->v8),
    # "exact" = reprise de la MÊME phase, empreinte de dataset
    # identique exigée ; un état hérité sans empreinte ne peut pas
    # prouver la même phase et est refusé en exact. None = chemin
    # historique des anciens lanceurs (aucun contrôle de corpus).
    if resume_mode not in (None, "phase", "exact"):
        raise ValueError("resume_mode inconnu : %r" % (resume_mode,))
    import numpy as _np
    with _np.load(path) as data:
        meta = json.loads(str(data["meta_json"][0]))
        for key in ("name", "vocab_size", "d_model", "n_layer", "use_rope", "tokenizer", "tokenizer_merges_sha256"):
            expected = getattr(config, key, None)
            if meta.get(key) != expected:
                raise ValueError(
                    "Reprise incompatible : %s=%r dans l'état, %r dans la config"
                    % (key, meta.get(key), expected))
        if resume_mode == "exact":
            saved_sha = str(meta.get("dataset_sha256") or "")
            if not saved_sha or saved_sha != dataset_sha256:
                raise ValueError(
                    "Reprise exact refusée : empreinte dataset de "
                    "l'état %r != %r (même phase non prouvée ; "
                    "déclarer resume_mode='phase' pour une "
                    "transition de corpus)"
                    % (saved_sha, dataset_sha256))
        for name in params:
            saved = data["param::" + name]
            if saved.shape != params[name].shape:
                raise ValueError("Reprise incompatible : forme de %s" % name)
            params[name][:] = saved
            opt.m[name][:] = data["m::" + name]
            opt.v[name][:] = data["v::" + name]
        opt.t = int(data["opt_t"][0])
        return int(data["step"][0])


def train(
    config: ShionConfig,
    corpus_text: Optional[str] = None,
    out_dir: str = "",
    steps: int = 400,
    seq_len: int = 96,
    grad_accum_steps: int = 4,
    batch_size: int = 1,
    lr: float = 3e-3,
    seed: int = 0,
    log_every: int = 20,
    save_every: Optional[int] = None,
    state_dir: Optional[str] = None,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    val_fraction: float = 0.1,
    val_every: Optional[int] = None,
    val_batches: int = 4,
    resume_from: Optional[str] = None,
    resume_mode: Optional[str] = None,
    tokenizer_kind: Optional[str] = None,
    merges_path: Optional[str] = None,
    dataset_jsonl: Optional[str] = None,
    val_dataset_jsonl: Optional[str] = None,
    completion_only: bool = False,
    completion_length_bucket: bool = False,
    completion_epoch_sampling: bool = False,
    regenerate_dataset: bool = False,
    dataset_seed: int = 20261220,
    eval_tasks_path: Optional[str] = None,
    history: Optional[list] = None,
) -> Dict[str, float]:
    """Boucle d'entraînement complète (Track B : schedule, clipping,
    validation, reprise).

    - Batch : `steps` compte des MICRO-LOTS. Avec batch_size=1 (défaut),
      un micro-lot = une séquence : comportement historique exact. Avec
      batch_size=B > 1, un micro-lot = B séquences en un forward/backward
      batché (gradient = moyenne des B gradients, perte normalisée par
      B*seq_len) ; les jetons par micro-lot passent à B*seq_len et un pas
      d'optimiseur moyenne B*grad_accum_steps séquences. À budget de
      jetons ET nombre de pas d'optimiseur fixés (lot effectif inchangé),
      diviser `steps` et `grad_accum_steps` par B.

    - LR : warmup linéaire (`warmup_steps` pas d'optimiseur) puis cosinus
      vers lr*min_lr_ratio (voir lr_at_step). warmup_steps=0 et
      min_lr_ratio=1 reproduisent le LR constant historique.
    - Clipping de la norme globale des gradients à `max_grad_norm`
      (<=0 désactive) avant chaque pas d'optimiseur.
    - Validation : les derniers `val_fraction` du corpus (tranche
      contiguë, jamais vue en entraînement) servent à mesurer une perte
      de validation déterministe tous les `val_every` micro-pas
      (défaut : log_every). val_fraction=0 désactive.
    - Reprise : `resume_from` pointe sur un training_state.npz écrit par
      un appel précédent (paramètres FP32 + moments Adam + pas) ; les
      `steps` demandés s'ajoutent alors au pas repris. L'état est réécrit
      à chaque checkpoint intermédiaire et à la fin, dans
      <out_dir>/training_state.npz.
    - `save_every` : checkpoint intermédiaire tous les N micro-pas.
    - Tokenizer : `tokenizer_kind` (défaut : config.tokenizer) vaut
      "byte" (historique, vocab 260) ou "bpe" (fusions `merges_path`
      obligatoires, vocabulaire issu des fusions, empreinte déclarée
      dans le checkpoint et l'état de reprise ; les fusions sont
      embarquées dans le checkpoint pour le décodage moteur).
    - Données : soit `corpus_text` (texte brut, validation = tranche
      contiguë finale), soit `dataset_jsonl` (enregistrements
      synthétiques user/assistant au format Q:/R: de l'inférence,
      partage train/val disjoint par enregistrement). Avec
      `regenerate_dataset`, le JSONL est régénéré de façon déterministe
      (graine `dataset_seed`, disjonction éval si `eval_tasks_path`)
      avant chargement. Le corpus historique shion/corpus/*.txt n'est
      jamais lu par ce chemin : provenance inconnue, bloqué.
    - Completion-only (`completion_only=True`, dataset_jsonl
      uniquement) : un enregistrement = une séquence paddée à `seq_len`
      (192/256 si les réponses sont longues), préfixe prompt identique à
      l'inférence, perte uniquement sur " réponse\\n\\n" + EOS
      (encode_completion_example), lots d'enregistrements tirés avec
      remise au lieu de fenêtres de flux. Enregistrements plus longs que
      seq_len écartés et comptés dans le résumé
      (enregistrements_ignores_*), jamais tronqués. Perte train et
      validation = moyenne par enregistrement des jetons supervisés
      (model.cross_entropy_loss) ; validation déterministe sur les
      `val_batches` premiers enregistrements val (val_batches <= 0 :
      tous), NON comparable à la perte tous-jetons historique. Le résumé
      ajoute completion_only, jetons_supervises_train/vus et les comptes
      d'écartés. Défaut False : chemin historique inchangé."""
    if not out_dir:
        raise ValueError("train() : out_dir est obligatoire.")
    if batch_size < 1:
        raise ValueError("train() : batch_size doit valoir >= 1, reçu %r"
                         % (batch_size,))
    if completion_only and not dataset_jsonl:
        raise ValueError(
            "train() : completion_only exige dataset_jsonl "
            "(enregistrements user/assistant) ; un corpus_text brut n'a "
            "pas de frontière prompt/complétion.")
    config, encode, bpe = resolve_tokenizer(config, tokenizer_kind,
                                            merges_path)
    rng = np.random.default_rng(seed)
    n_train_records = n_val_records = 0
    train_examples = val_examples = None
    train_stats = val_stats = None
    if dataset_jsonl:
        if regenerate_dataset or not os.path.isfile(dataset_jsonl):
            records = regenerate_synthetic_dataset(
                dataset_jsonl, seed=dataset_seed,
                eval_tasks_path=eval_tasks_path)
        else:
            records = load_synthetic_jsonl(dataset_jsonl)
        if val_dataset_jsonl:
            # Split externe explicite (ex. group-aware v3 : les groupes
            # contrastifs ne doivent pas être séparés train/val).
            train_records = records
            val_records = load_synthetic_jsonl(val_dataset_jsonl)
        else:
            train_records, val_records = split_records(
                records, val_fraction=val_fraction or 0.0, seed=seed)
        n_train_records, n_val_records = len(train_records), len(val_records)
        if completion_only:
            encode_raw = _raw_encoder(bpe)
            train_examples, train_stats = build_completion_examples(
                train_records, encode_raw, seq_len)
            if train_stats["kept"] == 0:
                raise ValueError(
                    "train() : aucun enregistrement ne tient dans "
                    "seq_len=%d en completion-only (plus grand seq_len "
                    "requis : %d) ; augmenter seq_len."
                    % (seq_len, train_stats["max_seq_len_needed"]))
            if val_records:
                val_examples, val_stats = build_completion_examples(
                    val_records, encode_raw, seq_len)
                if val_stats["kept"] == 0:
                    val_examples = None
            print("  completion-only : train %d/%d enregistrements gardés "
                  "(%d écartés > seq_len=%d, max requis %d), %d jetons "
                  "supervisés ; validation %s. Perte = moyenne par "
                  "enregistrement sur la complétion seule, non comparable "
                  "à la perte tous-jetons historique."
                  % (train_stats["kept"], train_stats["records"],
                     train_stats["skipped_too_long"], seq_len,
                     train_stats["max_seq_len_needed"],
                     train_stats["completion_tokens"],
                     ("%d/%d gardés" % (val_stats["kept"],
                                        val_stats["records"]))
                     if val_stats else "désactivée"))
            train_ids = val_ids = None
        else:
            train_ids = encode_records(train_records, encode)
            val_ids = encode_records(val_records, encode) if val_records else None
            if val_ids is not None and len(val_ids) <= seq_len + 1:
                val_ids = None
    else:
        if corpus_text is None:
            raise ValueError(
                "train() : fournir corpus_text ou dataset_jsonl.")
        # Texte brut : BOS/EOS encadrent le flux entier une seule fois
        # (comportement historique sans BOS conservé pour l'octet).
        if bpe is None:
            corpus_ids = np.array(
                tokenizer.encode(corpus_text, add_bos=False), dtype=np.int64)
        else:
            corpus_ids = np.array(encode(corpus_text), dtype=np.int64)
        # Tranche de validation contiguë en fin de corpus : des fenêtres
        # aléatoires train/val se recouvriraient et la validation mentirait.
        val_ids = None
        train_ids = corpus_ids
        if val_fraction and val_fraction > 0:
            cut = int(len(corpus_ids) * (1.0 - val_fraction))
            if cut > seq_len + 1 and len(corpus_ids) - cut > seq_len + 1:
                train_ids, val_ids = corpus_ids[:cut], corpus_ids[cut:]

    params = init_params(config, rng)
    state_dir = state_dir or os.path.join(out_dir, "_optimizer_state")
    opt = OffloadedAdam({k: v.shape for k, v in params.items()}, state_dir, lr=lr)
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "training_state.npz")
    start_step = 0
    dataset_sha256 = _dataset_fingerprint(
        dataset_jsonl, val_dataset_jsonl)
    if resume_from:
        start_step = _load_training_state(
            resume_from, params, opt, config,
            resume_mode=resume_mode, dataset_sha256=dataset_sha256)
        print("Reprise depuis %s au pas %d" % (resume_from, start_step))

    has_val = val_ids is not None or val_examples is not None

    def evaluate_val():
        if val_examples is not None:
            return _evaluate_completion_loss(
                params, config, val_examples, val_batches,
                batch_size=batch_size)
        return _evaluate_loss(params, config, val_ids, seq_len,
                              val_batches, seed=seed + 7919,
                              batch_size=batch_size)

    initial_val = None
    if has_val:
        initial_val = evaluate_val()
        print("  validation initiale%s : perte=%.4f"
              % (" (completion-only)" if completion_only else "",
                 initial_val))
    total_opt_steps = max(1, math.ceil(steps / grad_accum_steps))
    # Le planning LR est relatif à CE segment d'entraînement : à la
    # reprise, opt.t compte les pas des segments précédents et le
    # cosinus repart sur la durée du segment (warmup inclus). Sans ce
    # décalage, une reprise au pas >= total_opt_steps restait collée au
    # LR plancher pendant tout le segment (mesuré : 5e-05 constant au
    # lieu du pic 5e-04 demandé, run conditioning phase 1).
    initial_opt_t = opt.t
    losses = []
    val_losses = []
    clipped = 0
    accum_grads = zero_like_params(params)
    accum_count = 0
    t0 = time.time()
    val_every = val_every or log_every

    def optimizer_step():
        nonlocal accum_grads, accum_count, clipped
        for name in accum_grads:
            accum_grads[name] /= accum_count
        if clip_grads(accum_grads, max_grad_norm) > max_grad_norm > 0:
            clipped += 1
        opt.lr = lr_at_step(opt.t - initial_opt_t + 1, total_opt_steps, lr,
                            warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
        opt.step(params, accum_grads)
        for name in accum_grads:  # réutilisé en place (pas de réallocation)
            accum_grads[name][:] = 0.0
        accum_count = 0

    # batch_size=1 : itérateur historique (mêmes tirages, même calcul).
    # batch_size>1 : lots (B, seq_len) ; accum_grads somme des gradients
    # DÉJÀ moyennés par séquence, optimizer_step divise par le nombre de
    # micro-lots -- moyenne exacte sur B*accum_count séquences, y compris
    # l'accumulation partielle finale. Completion-only : mêmes garanties,
    # l'unité tirée est un enregistrement et le masque voyage avec le lot
    # (None sur le chemin historique).
    if completion_only:
        lots = iter_completion_batches(
            train_examples, steps, rng, batch_size,
            length_bucket=completion_length_bucket,
            epoch_sampling=completion_epoch_sampling)
    elif batch_size == 1:
        lots = ((ids, targets, None) for ids, targets in
                iter_microbatches(train_ids, seq_len, steps, rng))
    else:
        lots = ((ids, targets, None) for ids, targets in
                iter_batches(train_ids, seq_len, steps, rng, batch_size))
    supervised_seen = 0
    positions_seen = 0
    for step, (ids, targets, loss_mask) in enumerate(lots, start=1):
        loss, dlogits, cache = forward_loss(params, config, ids, targets,
                                            loss_mask=loss_mask)
        positions_seen += int(ids.size)
        if loss_mask is not None:
            supervised_seen += int(round(float(loss_mask.sum())))
        grads = backward(dlogits, cache, config)
        for name, g in grads.items():
            accum_grads[name] += g
        accum_count += 1
        losses.append(float(loss))

        if accum_count >= grad_accum_steps:
            optimizer_step()

        if step % log_every == 0 or step == steps:
            recent = losses[-log_every:]
            print("pas %4d/%d  perte(moy. %d derniers)=%.4f  lr=%.2e  %.1fs écoulées"
                  % (start_step + step, start_step + steps, len(recent),
                     sum(recent) / len(recent), opt.lr, time.time() - t0))
            if history is not None:
                history.append({"step": start_step + step,
                                "train_loss_recent": sum(recent) / len(recent),
                                "lr": opt.lr,
                                "elapsed_s": round(time.time() - t0, 1)})

        if has_val and (step % val_every == 0 or step == steps):
            v = evaluate_val()
            val_losses.append(v)
            print("  validation%s (pas %d) : perte=%.4f"
                  % (" (completion-only)" if completion_only else "",
                     start_step + step, v))
            if history is not None:
                entry = {"step": start_step + step, "val_loss": v,
                         "elapsed_s": round(time.time() - t0, 1)}
                if completion_only:
                    entry["completion_only"] = True
                history.append(entry)

        if save_every and (step % save_every == 0) and step != steps:
            save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config, bpe_merges=bpe)
            _save_training_state(state_path, params, opt, start_step + step, config,
                             dataset_sha256=dataset_sha256,
                                 batch_size=batch_size,
                                 completion_only=completion_only)
            print("  -- checkpoint intermédiaire écrit (pas %d)" % (start_step + step))

    if accum_count > 0:
        optimizer_step()
    opt.flush()
    save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config, bpe_merges=bpe)
    _save_training_state(state_path, params, opt, start_step + steps, config,
                         dataset_sha256=dataset_sha256,
                         batch_size=batch_size,
                         completion_only=completion_only)

    derniers = losses[-log_every:]
    if completion_only:
        # jetons_* = positions réelles (hors padding) des exemples gardés.
        jetons_train = float(train_stats["real_tokens"])
        jetons_val = float(val_stats["real_tokens"]) if val_stats else 0.0
    else:
        jetons_train = float(len(train_ids))
        jetons_val = float(len(val_ids)) if val_ids is not None else 0.0
    resume = {"perte_initiale": losses[0],
              "perte_finale": sum(derniers) / len(derniers),
              "pas_total": float(start_step + steps),
              "clippings": float(clipped),
              "vocab_size": float(config.vocab_size),
              "jetons_train": jetons_train,
              "jetons_validation": jetons_val,
              "enregistrements_train": float(n_train_records),
              "enregistrements_validation": float(n_val_records),
              "batch_size": float(batch_size),
              "seq_len": float(seq_len),
              "completion_only": float(completion_only),
              # Positions réellement traitées (padding restant inclus ;
              # inférieur à steps*batch*seq_len en length-bucket).
              "jetons_vus": float(positions_seen)}
    if completion_only:
        resume["enregistrements_ignores_train"] = float(
            train_stats["skipped_too_long"])
        resume["enregistrements_ignores_validation"] = float(
            val_stats["skipped_too_long"]) if val_stats else 0.0
        resume["jetons_supervises_train"] = float(
            train_stats["completion_tokens"])
        resume["jetons_supervises_vus"] = float(supervised_seen)
    if initial_val is not None:
        resume["perte_validation_initiale"] = initial_val
    if val_losses:
        resume["perte_validation_finale"] = val_losses[-1]
    print("Checkpoint écrit dans %s — perte %.4f -> %.4f"
          % (out_dir, resume["perte_initiale"], resume["perte_finale"]))
    return resume


def _corpus_from_dir(corpus_dir: str) -> str:
    textes = []
    if os.path.isdir(corpus_dir):
        for nom in sorted(os.listdir(corpus_dir)):
            chemin = os.path.join(corpus_dir, nom)
            if nom.endswith(".txt") and os.path.isfile(chemin):
                with open(chemin, "r", encoding="utf-8") as f:
                    textes.append(f.read())
    if not textes:
        raise FileNotFoundError(
            "Aucun corpus .txt trouvé dans %r. Le corpus historique "
            "shion/corpus/ est déprécié (ne pas entraîner) ; utiliser "
            "--dataset-jsonl synthétique vérifié." % corpus_dir
        )
    return "\n".join(textes)


if __name__ == "__main__":
    import argparse

    from .config import PRESETS, get_config

    parser = argparse.ArgumentParser(description="Entraîne un modèle Shion sur un corpus local (auto-supervisé).")
    parser.add_argument("--preset", default="shion-nano", choices=sorted(PRESETS),
                         help="Palier à entraîner (voir config.py).")
    parser.add_argument("--corpus-dir", default=None,
                         help="Dossier de .txt explicite. Sans défaut : le "
                              "corpus historique shion/corpus/ est déprécié "
                              "(motifs UVI dépassés) et ne doit pas être "
                              "entraîné ; préférer --dataset-jsonl.")
    parser.add_argument("--out", default=None,
                         help="Dossier de sortie. Défaut : shion/weights/<preset>.")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seq-len", type=int, default=80)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1,
                         help="Séquences par micro-lot en un seul "
                              "forward/backward batché (défaut 1 = "
                              "historique). Lot effectif par pas "
                              "d'optimiseur : batch-size * grad-accum "
                              "séquences ; jetons par micro-lot : "
                              "batch-size * seq-len.")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--resume", default=None,
                         help="training_state.npz d'un entraînement précédent.")
    parser.add_argument("--tokenizer", default=None, choices=["byte", "bpe"],
                         help="Défaut : celui de la config du preset (byte).")
    parser.add_argument("--merges", default=None,
                         help="bpe_merges.json (obligatoire avec --tokenizer bpe).")
    parser.add_argument("--rope", action="store_true",
                         help="Active RoPE (opt-in, défaut désactivé).")
    parser.add_argument("--dataset-jsonl", default=None,
                         help="JSONL synthétique user/assistant ; remplace "
                              "--corpus-dir. Le corpus historique "
                              "shion/corpus/*.txt (provenance inconnue) "
                              "n'est jamais utilisé par ce chemin.")
    parser.add_argument("--completion-only", action="store_true",
                         help="Perte uniquement sur la complétion "
                              "(\" réponse\\n\\n\" + EOS), un enregistrement "
                              "= une séquence paddée à --seq-len, prompt "
                              "identique à l'inférence et masqué. Exige "
                              "--dataset-jsonl ; enregistrements trop "
                              "longs écartés et comptés, jamais tronqués. "
                              "Perte non comparable au tous-jetons.")
    parser.add_argument("--regenerate-dataset", action="store_true",
                         help="Régénère le JSONL synthétique (déterministe) "
                              "avant entraînement.")
    parser.add_argument("--dataset-seed", type=int, default=20261220)
    parser.add_argument("--val-dataset-jsonl", default=None,
                         help="JSONL de validation explicite (split "
                              "externe, ex. group-aware) ; remplace le "
                              "partage --val-fraction.")
    parser.add_argument("--eval-tasks", default=None,
                         help="tasks_public.jsonl (PR #3) pour la "
                              "disjonction à la régénération.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--val-batches", type=int, default=4)
    args = parser.parse_args()

    from dataclasses import replace as _replace
    cfg = get_config(args.preset)
    if args.rope:
        cfg = _replace(cfg, use_rope=True,
                       name=cfg.name + "-rope"
                       + ("-bpe" if args.tokenizer == "bpe" else ""))
    out_dir = args.out or os.path.join(os.path.dirname(__file__), "weights", cfg.name)
    if args.completion_only and not args.dataset_jsonl:
        parser.error("--completion-only exige --dataset-jsonl "
                     "(enregistrements user/assistant).")
    texte = None
    if not args.dataset_jsonl:
        if not args.corpus_dir:
            parser.error("fournir --dataset-jsonl (synthétique vérifié) "
                         "ou --corpus-dir explicite ; le corpus "
                         "historique shion/corpus/ est déprécié et ne "
                         "doit pas être entraîné.")
        texte = _corpus_from_dir(args.corpus_dir)
        print("Corpus : %d caractères, config=%s, backend=%s"
              % (len(texte), cfg.name, "GPU (CuPy)" if GPU else "CPU (NumPy)"))
    else:
        print("Dataset synthétique : %s, config=%s, backend=%s"
              % (args.dataset_jsonl, cfg.name,
                 "GPU (CuPy)" if GPU else "CPU (NumPy)"))
    train(cfg, texte, out_dir, steps=args.steps, seq_len=args.seq_len,
          grad_accum_steps=args.grad_accum, batch_size=args.batch_size,
          lr=args.lr, seed=args.seed,
          log_every=args.log_every, save_every=args.save_every,
          warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
          max_grad_norm=args.max_grad_norm, val_fraction=args.val_fraction,
          val_batches=args.val_batches, resume_from=args.resume,
          tokenizer_kind=args.tokenizer, merges_path=args.merges,
          dataset_jsonl=args.dataset_jsonl,
          val_dataset_jsonl=args.val_dataset_jsonl,
          completion_only=args.completion_only,
          regenerate_dataset=args.regenerate_dataset,
          dataset_seed=args.dataset_seed, eval_tasks_path=args.eval_tasks)
