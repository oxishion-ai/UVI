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
from dataclasses import asdict
from typing import Dict, Iterator, List, Optional, Tuple

from .backend import GPU, to_device, to_numpy, xp as np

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

# --- Tokenizer BPE / données synthétiques (Track B, PR #6 reconstruite) ---
# Chemin historique : tokenizer octet (vocab 260) sur texte brut. Chemin
# BPE opt-in (config tokenizer="bpe" ou --tokenizer bpe) : vocabulaire
# issu des fusions, empreinte déclarée dans checkpoint et état de reprise.
# Les anciennes fusions MIXTES (synthétique + corpus historique déprécié,
# première tête PR #5) sont refusées par empreinte de fichier ET empreinte
# canonique, même renommées/reformatées ; le manifeste de provenance
# CORRESPONDANT (<stem>_manifest.json) illisible, incohérent ou
# déclarant le corpus historique est aussi refusé (fail-closed).
# Les fusions à provenance autorisée (synthétique vérifié, corpus jouet
# de test) restent acceptées : ce n'est pas une liste blanche fermée.

_BLOCKED_MERGES_FILE_SHA256 = {
    "5a3c28ac28c6f615e12572bba36ba9e643377d6fc56468f54e415bfd70824970",
}
_BLOCKED_MERGES_CANONICAL_SHA256 = {
    "679d6d2d76ff46afee65fb0988cf8e79ad39ac3dd2bf0baa837c5a45fd344335",
}


def _check_merges_provenance(merges_path: str, bpe) -> None:
    with open(merges_path, "rb") as handle:
        file_sha = hashlib.sha256(handle.read()).hexdigest()
    if file_sha in _BLOCKED_MERGES_FILE_SHA256 \
            or bpe.merges_sha256() in _BLOCKED_MERGES_CANONICAL_SHA256:
        raise ValueError(
            "Fusions BPE refusées : artefact mixte entraîné aussi sur le "
            "corpus historique déprécié (empreinte bloquée). Utiliser les "
            "fusions synthétiques seules de shion_data/data/ "
            "(bpe_merges.json PR #5 ou bpe_merges_synthetic.json PR #6).")
    # Manifeste CORRESPONDANT à l'artefact : <stem>_manifest.json
    # (bpe_merges.json -> bpe_merges_manifest.json, PR #5 ;
    # bpe_merges_synthetic.json -> bpe_merges_synthetic_manifest.json,
    # PR #6). Seul ce manifeste est contrôlé : celui d'un autre artefact
    # coexistant dans le même dossier ne concerne pas celui-ci. Sans
    # manifeste correspondant (fixtures locales), l'artefact reste
    # accepté -- pas de liste blanche fermée. Mais un manifeste
    # correspondant présent est vérifié fail-closed : illisible,
    # incohérent (artifact ou empreinte) ou déclarant le corpus
    # historique => refus, jamais de retour silencieux.
    stem = os.path.splitext(os.path.basename(merges_path))[0]
    manifest_path = os.path.join(
        os.path.dirname(os.path.abspath(merges_path)),
        stem + "_manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(
                "Fusions BPE refusées : manifeste de provenance "
                "correspondant illisible (%s) : %s"
                % (manifest_path, exc)) from exc
        if not isinstance(manifest, dict):
            raise ValueError(
                "Fusions BPE refusées : manifeste de provenance "
                "correspondant incohérent (pas un objet JSON) : %s"
                % manifest_path)
        artifact = os.path.basename(str(manifest.get("artifact", "")))
        if artifact != os.path.basename(merges_path):
            raise ValueError(
                "Fusions BPE refusées : le manifeste correspondant %s "
                "désigne un autre artefact (%r != %r)."
                % (manifest_path, artifact,
                   os.path.basename(merges_path)))
        declared = manifest.get("merges_sha256")
        if declared != file_sha:
            raise ValueError(
                "Fusions BPE refusées : empreinte %s != manifeste de "
                "provenance %s" % (file_sha, declared))
        historical = manifest.get("historical_corpus") or {}
        if not isinstance(historical, dict):
            raise ValueError(
                "Fusions BPE refusées : manifeste de provenance "
                "correspondant incohérent (historical_corpus).")
        if historical.get("trained_on"):
            raise ValueError(
                "Fusions BPE refusées : le manifeste déclare un "
                "entraînement sur le corpus historique déprécié.")


def resolve_tokenizer(config: ShionConfig, tokenizer_kind: Optional[str] = None,
                      merges_path: Optional[str] = None):
    """Résout (config effective, encodeur, fusions|None)."""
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
        _check_merges_provenance(merges_path, bpe)
        cfg = replace(config, tokenizer="bpe", vocab_size=bpe.vocab_size,
                      tokenizer_merges_sha256=bpe.merges_sha256())
        return cfg, (lambda text: bpe.encode(
            text, add_bos=True, add_eos=True)), bpe
    raise ValueError("Tokenizer inconnu : %r (byte|bpe)." % kind)


def format_record_text(record: dict) -> str:
    """Format Q:/R: identique à l'inférence (engine.chat)."""
    user = assistant = ""
    for message in record.get("messages", []):
        if message.get("role") == "user":
            user = message.get("content", "")
        elif message.get("role") == "assistant":
            assistant = message.get("content", "")
    if not user or not assistant:
        raise ValueError(
            "Enregistrement sans user/assistant : %r" % record.get("id"))
    return "Q: %s\nR: %s\n\n" % (user.strip(), assistant.strip())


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
    from shion_data.synthetic import (assert_pinned_eval_source,
                                     generate_dataset, load_eval_digests,
                                     write_jsonl)
    from pathlib import Path
    # Sans --eval-tasks explicite, les empreintes publiques commitées du
    # jeu figé PR #3 font foi : régénérer sans aucun filtrage produirait
    # un autre jeu (autre SHA) en silence (revue Ylan PR #7).
    eval_source = eval_tasks_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "shion_data", "data", "eval_digests.json")
    if not os.path.isfile(eval_source):
        raise ValueError(
            "Régénération refusée : source d'empreintes d'évaluation "
            "introuvable (%s) ; fournir --eval-tasks (jeu figé PR #3) "
            "ou restaurer shion_data/data/eval_digests.json."
            % eval_source)
    assert_pinned_eval_source(eval_source)
    prompt_hashes, output_hashes, _n = load_eval_digests(eval_source)
    records, _stats = generate_dataset(
        seed=seed, eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    write_jsonl(records, Path(path))
    return records


def split_records(records: List[dict], val_fraction: float = 0.1,
                  seed: int = 0):
    """Partage train/val disjoint au niveau enregistrement (hash id)."""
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


def _corpus_identity(corpus_text: str) -> str:
    return hashlib.sha256(corpus_text.encode("utf-8")).hexdigest()


def _save_training_state(path, params, opt, step, config, *, rng=None,
                         accum_grads=None, accum_count=0, run_meta=None):
    """État EXACT de reprise, distinct du checkpoint quantifié de
    déploiement : reprendre depuis l'INT4 perdrait la précision et
    l'état de l'optimiseur.

    Pour que la reprise soit RÉELLEMENT exacte (mêmes poids qu'un run
    ininterrompu de même longueur prévue, revue PR #4), l'état contient
    tout ce qui détermine la suite du calcul, pas seulement les poids :
    paramètres FP32, moments Adam et compteur, état du générateur de
    tirage des lots, gradients partiels accumulés et leur compteur
    (interruption en milieu de groupe d'accumulation), calendrier LR
    et son origine (`schedule_start_opt_t` : 0 sur un run neuf, opt.t
    au lancement d'une prolongation extend — sans elle, la reprise
    exacte d'une prolongation interrompue réindexerait le calendrier
    sur opt.t absolu), longueur prévue du run, identité du corpus et
    config complète (voir _load_training_state pour la vérification)."""
    import numpy as _np
    arrays = {"step": _np.array([step]), "opt_t": _np.array([opt.t]),
              "accum_count": _np.array([accum_count])}
    for name, arr in params.items():
        arrays["param::" + name] = to_numpy(arr).astype(_np.float32)
        arrays["m::" + name] = to_numpy(opt.m[name]).astype(_np.float32)
        arrays["v::" + name] = to_numpy(opt.v[name]).astype(_np.float32)
        grad = (accum_grads or {}).get(name)
        arrays["grad::" + name] = (to_numpy(grad).astype(_np.float32)
                                   if grad is not None
                                   else _np.zeros(arr.shape, dtype=_np.float32))
    meta = {"config": asdict(config), "run": dict(run_meta or {})}
    if rng is not None:
        # État du tirage des lots (PCG64) : sans lui, la reprise rejoue
        # les premiers lots au lieu de continuer la suite.
        meta["rng_state"] = rng.bit_generator.state
    arrays["meta_json"] = _np.array([json.dumps(meta)])
    tmp = path + ".tmp.npz"
    _np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _load_training_state(path, params, opt, config, *, rng=None,
                         expected_run=None):
    """Charge un état de reprise en vérifiant TOUT ce qui doit l'être.

    - Config complète pertinente (tous les champs de ShionConfig, dont
      n_head et rope_theta : un checkpoint entraîné avec une autre
      topologie ou un autre theta ne doit jamais être repris en silence).
    - Identité du corpus/tokenizer et paramètres d'entraînement
      (`expected_run`) : en mode exact, tout écart est refusé ; en mode
      prolongation, seuls l'identité (corpus, seq_len) est exigée, le
      calendrier peut changer explicitement.
    - Un état ancien/incomplet (sans état RNG ni gradients partiels) est
      refusé : il ne permet pas une reprise exacte et ne doit pas la
      promettre.

    Retourne (pas, gradients partiels restaurés, compteur, meta run)."""
    import numpy as _np
    with _np.load(path) as data:
        meta = json.loads(str(data["meta_json"][0]))
        saved_config = meta.get("config")
        if not isinstance(saved_config, dict) or "rng_state" not in meta \
                or "accum_count" not in data.files:
            raise ValueError(
                "Reprise impossible : état d'entraînement ancien ou "
                "incomplet (config complète, état du tirage et gradients "
                "partiels requis pour une reprise exacte)")
        for key, expected in asdict(config).items():
            if saved_config.get(key) != expected:
                raise ValueError(
                    "Reprise incompatible : %s=%r dans l'état, %r dans la config"
                    % (key, saved_config.get(key), expected))
        run_meta = meta.get("run") or {}
        # Compatibilité ascendante (rejeu Ylan PR #7) : un état produit
        # par PR #6 ne contient pas batch_size — le champ n'existait
        # pas, et le seul chemin possible était batch_size=1. L'absence
        # vaut donc 1 par construction (pas une valeur devinée) : la
        # reprise exacte/prolongation en batch 1 est licite, tout
        # batch > 1 reste refusé par la vérification ci-dessous.
        if "batch_size" not in run_meta:
            run_meta["batch_size"] = 1
        elif not isinstance(run_meta["batch_size"], int) \
                or run_meta["batch_size"] < 1:
            raise ValueError(
                "Reprise impossible : batch_size incohérent dans l'état "
                "(%r)" % (run_meta["batch_size"],))
        for key, expected in (expected_run or {}).items():
            if run_meta.get(key) != expected:
                raise ValueError(
                    "Reprise incompatible : %s=%r dans l'état, %r demandé "
                    "(reprendre avec les mêmes paramètres, ou "
                    "resume_mode='extend' pour prolonger avec un autre "
                    "calendrier)" % (key, run_meta.get(key), expected))
        saved_names = {k[len("param::"):] for k in data.files
                       if k.startswith("param::")}
        if saved_names != set(params):
            raise ValueError(
                "Reprise incompatible : tenseurs de l'état %s != config %s"
                % (sorted(saved_names), sorted(params)))
        accum_grads = {}
        for name in params:
            for prefix, target in (("param::", params), ("m::", opt.m),
                                   ("v::", opt.v)):
                saved = data[prefix + name]
                if saved.shape != target[name].shape:
                    raise ValueError("Reprise incompatible : forme de %s%s"
                                     % (prefix, name))
                target[name][:] = saved
            grad = data["grad::" + name]
            if grad.shape != params[name].shape:
                raise ValueError("Reprise incompatible : forme de grad::%s" % name)
            # Sur le backend actif : en GPU, accumuler un gradient CuPy
            # dans un tableau NumPy hôte échouerait.
            accum_grads[name] = to_device(grad.astype(params[name].dtype))
        opt.t = int(data["opt_t"][0])
        step = int(data["step"][0])
        accum_count = int(data["accum_count"][0])
        origin = run_meta.get("schedule_start_opt_t")
        if origin is not None and (not isinstance(origin, int)
                                   or not 0 <= origin <= opt.t):
            raise ValueError(
                "Reprise impossible : origine du calendrier LR "
                "incohérente (schedule_start_opt_t=%r, opt_t=%r)"
                % (origin, opt.t))
        planned = run_meta.get("planned_total_steps")
        accum_steps = run_meta.get("grad_accum_steps")
        if not isinstance(planned, int) or not 0 <= step <= planned \
                or not isinstance(accum_steps, int) \
                or not 0 <= accum_count < accum_steps:
            raise ValueError(
                "Reprise impossible : état incohérent (pas=%r, "
                "longueur prévue=%r, accumulation=%r/%r)"
                % (step, planned, accum_count, accum_steps))
        if rng is not None:
            rng.bit_generator.state = meta["rng_state"]
        return step, accum_grads, accum_count, run_meta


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
    resume_mode: str = "exact",
    tokenizer_kind: Optional[str] = None,
    merges_path: Optional[str] = None,
    dataset_jsonl: Optional[str] = None,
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
      un appel précédent ; les `steps` demandés s'ajoutent au pas repris.
      Deux modes explicites (revue PR #4) :
      * resume_mode="exact" (défaut) : continuation du run PRÉVU —
        état du tirage des lots, gradients partiels, calendrier LR
        global et longueur prévue sont restaurés, donc interrompre puis
        reprendre donne exactement les mêmes poids qu'un run
        ininterrompu de même longueur. Corpus, seq_len, accumulation,
        LR/warmup/min_lr_ratio et clipping doivent être identiques à
        ceux de l'état (refus sinon), et on ne peut pas dépasser la
        longueur prévue. La graine `seed` ne sert qu'à l'initialisation
        fraîche : à la reprise, c'est l'état RNG sauvegardé qui fait foi.
      * resume_mode="extend" : prolongation assumée — poids, moments,
        tirage et gradients partiels continuent, mais un NOUVEAU
        calendrier (warmup + cosinus sur les `steps` demandés) démarre ;
        ce n'est pas la continuation exacte du run initial. L'identité
        du corpus, seq_len et batch_size restent exigées (changer
        batch_size = nouveau protocole, pas une reprise). L'origine du calendrier
        (schedule_start_opt_t) est persistée : interrompre la
        prolongation puis la continuer en mode exact reproduit la
        prolongation ininterrompue bit à bit. L'origine du nouveau
        calendrier (`schedule_start_opt_t` = opt.t au lancement) est
        persistée dans l'état : interrompre la prolongation puis la
        continuer en mode exact reproduit donc exactement la
        prolongation ininterrompue. Un état ancien sans origine
        connue est refusé en mode exact (impossible de savoir si son
        calendrier partait de 0 ou d'une prolongation) ; extend reste
        possible, avec une nouvelle origine.
      L'état est réécrit à chaque checkpoint intermédiaire et à la fin,
      dans <out_dir>/training_state.npz.
    - `save_every` : checkpoint intermédiaire tous les N micro-pas."""
    if not out_dir:
        raise ValueError("train() : out_dir est obligatoire.")
    if batch_size < 1:
        raise ValueError("train() : batch_size doit valoir >= 1, reçu %r"
                         % (batch_size,))
    config, encode, bpe = resolve_tokenizer(config, tokenizer_kind,
                                            merges_path)
    rng = np.random.default_rng(seed)
    n_train_records = n_val_records = 0
    if dataset_jsonl:
        if regenerate_dataset or not os.path.isfile(dataset_jsonl):
            records = regenerate_synthetic_dataset(
                dataset_jsonl, seed=dataset_seed,
                eval_tasks_path=eval_tasks_path)
        else:
            records = load_synthetic_jsonl(dataset_jsonl)
        train_records, val_records = split_records(
            records, val_fraction=val_fraction or 0.0, seed=seed)
        n_train_records, n_val_records = len(train_records), len(val_records)
        train_ids = encode_records(train_records, encode)
        val_ids = encode_records(val_records, encode) if val_records else None
        if val_ids is not None and len(val_ids) <= seq_len + 1:
            val_ids = None
        # Identité du run : le dataset exact (enregistrements formatés),
        # pas seulement son chemin.
        corpus_identity = _corpus_identity("\n".join(
            format_record_text(r) for r in records))
    else:
        if corpus_text is None:
            raise ValueError(
                "train() : fournir corpus_text ou dataset_jsonl.")
        if bpe is None:
            corpus_ids = np.array(
                tokenizer.encode(corpus_text, add_bos=False), dtype=np.int64)
        else:
            corpus_ids = np.array(encode(corpus_text), dtype=np.int64)
        # Tranche de validation contiguë en fin de corpus.
        val_ids = None
        train_ids = corpus_ids
        if val_fraction and val_fraction > 0:
            cut = int(len(corpus_ids) * (1.0 - val_fraction))
            if cut > seq_len + 1 and len(corpus_ids) - cut > seq_len + 1:
                train_ids, val_ids = corpus_ids[:cut], corpus_ids[cut:]
        corpus_identity = _corpus_identity(corpus_text)

    if steps <= 0:
        raise ValueError("steps doit être > 0")
    if resume_mode not in ("exact", "extend"):
        raise ValueError("resume_mode inconnu : %r (exact|extend)" % resume_mode)
    params = init_params(config, rng)
    state_dir = state_dir or os.path.join(out_dir, "_optimizer_state")
    opt = OffloadedAdam({k: v.shape for k, v in params.items()}, state_dir, lr=lr)
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "training_state.npz")
    # Identité du run : tout ce qui détermine la suite du calcul.
    run_meta = {
        "corpus_sha256": corpus_identity,
        "seq_len": seq_len,
        "grad_accum_steps": grad_accum_steps,
        # batch_size fait partie de l'identité du run (revue Ylan PR #7) :
        # il détermine les tirages groupés et la pondération des
        # gradients partiels ; en changer n'est pas une reprise exacte
        # (ni une prolongation du même protocole), c'est un nouveau run.
        "batch_size": batch_size,
        "lr": lr, "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio, "max_grad_norm": max_grad_norm,
        "val_fraction": val_fraction,
        "adam_beta1": opt.beta1, "adam_beta2": opt.beta2, "adam_eps": opt.eps,
        # L'égalité bit à bit n'est promise que sur le même backend :
        # CPU (NumPy) et GPU (CuPy) n'arrondissent pas pareil.
        "backend": "gpu" if GPU else "cpu",
    }
    start_step = 0
    accum_grads = zero_like_params(params)
    accum_count = 0
    # Origine du calendrier LR (opt.t au lancement du segment courant) :
    # 0 sur un run neuf, opt.t au lancement d'une prolongation, valeur
    # restaurée en reprise exacte. Persistée dans l'état : sans elle,
    # une prolongation interrompue puis continuée en exact indexerait
    # le cosinus sur opt.t absolu au lieu de l'indice dans le segment
    # (revue PR #4, rejeu du 18 déc.).
    schedule_start_opt_t = 0
    # Longueur prévue du run (micro-pas) et horizon du calendrier LR.
    planned_total = steps
    total_opt_steps = max(1, math.ceil(steps / grad_accum_steps))
    if resume_from:
        if resume_mode == "exact":
            expected = dict(run_meta)
        else:  # prolongation : identité exigée, calendrier libre
            expected = {k: run_meta[k] for k in
                        ("corpus_sha256", "seq_len", "batch_size",
                         "val_fraction",
                         "adam_beta1", "adam_beta2", "adam_eps")}
        start_step, accum_grads, accum_count, saved_run = _load_training_state(
            resume_from, params, opt, config, rng=rng,
            expected_run=expected)
        if resume_mode == "exact":
            if "schedule_start_opt_t" not in saved_run:
                # État écrit avant la persistance de l'origine : on ne
                # peut pas distinguer un run initial (origine 0) d'une
                # prolongation (origine > 0), donc pas de promesse
                # d'exactitude. Une prolongation explicite reste
                # possible : elle démarre un nouveau calendrier.
                raise ValueError(
                    "Reprise exacte impossible : état sans origine du "
                    "calendrier LR (schedule_start_opt_t absent) ; "
                    "utiliser resume_mode='extend' pour repartir sur "
                    "un nouveau calendrier")
            schedule_start_opt_t = int(saved_run["schedule_start_opt_t"])
            planned_total = int(saved_run["planned_total_steps"])
            total_opt_steps = int(saved_run["total_opt_steps"])
            if start_step + steps > planned_total:
                raise ValueError(
                    "Reprise exacte impossible : %d + %d pas dépassent la "
                    "longueur prévue du run (%d) ; utiliser "
                    "resume_mode='extend' pour prolonger"
                    % (start_step, steps, planned_total))
        else:
            planned_total = start_step + steps
            schedule_start_opt_t = opt.t
        print("Reprise (%s) depuis %s au pas %d"
              % (resume_mode, resume_from, start_step))
    run_meta["planned_total_steps"] = planned_total
    run_meta["total_opt_steps"] = total_opt_steps
    run_meta["schedule_start_opt_t"] = schedule_start_opt_t
    initial_val = None
    if val_ids is not None:
        initial_val = _evaluate_loss(params, config, val_ids, seq_len,
                                     val_batches, seed=seed + 7919,
                                     batch_size=batch_size)
        print("  validation initiale : perte=%.4f" % initial_val)
    losses = []
    val_losses = []
    clipped = 0
    t0 = time.time()
    val_every = val_every or log_every

    def optimizer_step():
        nonlocal accum_grads, accum_count, clipped
        for name in accum_grads:
            accum_grads[name] /= accum_count
        if clip_grads(accum_grads, max_grad_norm) > max_grad_norm > 0:
            clipped += 1
        # Indice dans le segment courant, uniformément : run neuf
        # (origine 0), prolongation (origine = opt.t au lancement) et
        # reprise exacte d'une prolongation interrompue (origine
        # restaurée) partagent la même formule.
        schedule_step = opt.t - schedule_start_opt_t + 1
        opt.lr = lr_at_step(schedule_step, total_opt_steps, lr,
                            warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
        opt.step(params, accum_grads)
        for name in accum_grads:  # réutilisé en place (pas de réallocation)
            accum_grads[name][:] = 0.0
        accum_count = 0

    # batch_size=1 : itérateur historique (mêmes tirages, même calcul).
    # batch_size>1 : lots (B, seq_len) ; accum_grads somme des gradients
    # DÉJÀ moyennés par séquence, optimizer_step divise par le nombre de
    # micro-lots -- moyenne exacte sur B*accum_count séquences, y compris
    # l'accumulation partielle finale.
    lots = (iter_microbatches(train_ids, seq_len, steps, rng)
            if batch_size == 1 else
            iter_batches(train_ids, seq_len, steps, rng, batch_size))
    for step, (ids, targets) in enumerate(lots, start=1):
        loss, dlogits, cache = forward_loss(params, config, ids, targets)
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

        if val_ids is not None and (step % val_every == 0 or step == steps):
            v = _evaluate_loss(params, config, val_ids, seq_len,
                               val_batches, seed=seed + 7919,
                               batch_size=batch_size)
            val_losses.append(v)
            print("  validation (pas %d) : perte=%.4f" % (start_step + step, v))
            if history is not None:
                history.append({"step": start_step + step, "val_loss": v,
                                "elapsed_s": round(time.time() - t0, 1)})

        if save_every and (step % save_every == 0) and step != steps:
            save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config, bpe_merges=bpe)
            _save_training_state(state_path, params, opt, start_step + step,
                                 config, rng=rng, accum_grads=accum_grads,
                                 accum_count=accum_count, run_meta=run_meta)
            print("  -- checkpoint intermédiaire écrit (pas %d)" % (start_step + step))

    # Fin de segment : on ne vide un groupe partiel que si le run prévu
    # est terminé (ou en prolongation). En reprise exacte partielle, les
    # gradients partiels sont conservés dans l'état pour la suite.
    if accum_count > 0 and (resume_mode == "extend"
                            or start_step + steps >= planned_total):
        optimizer_step()
    opt.flush()
    save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config, bpe_merges=bpe)
    _save_training_state(state_path, params, opt, start_step + steps, config,
                         rng=rng, accum_grads=accum_grads,
                         accum_count=accum_count, run_meta=run_meta)

    derniers = losses[-log_every:]
    resume = {"perte_initiale": losses[0],
              "perte_finale": sum(derniers) / len(derniers),
              "pas_total": float(start_step + steps),
              "clippings": float(clipped),
              "vocab_size": float(config.vocab_size),
              "jetons_train": float(len(train_ids)),
              "jetons_validation": float(len(val_ids)) if val_ids is not None else 0.0,
              "enregistrements_train": float(n_train_records),
              "enregistrements_validation": float(n_val_records),
              "batch_size": float(batch_size),
              "jetons_vus": float(steps * batch_size * seq_len)}
    if initial_val is not None:
        resume["perte_validation_initiale"] = initial_val
    if val_losses:
        resume["perte_validation_finale"] = val_losses[-1]
    print("Checkpoint écrit dans %s — perte %.4f -> %.4f"
          % (out_dir, resume["perte_initiale"], resume["perte_finale"]))
    return resume


def _assert_not_historical(path: str, data: Optional[bytes] = None,
                           fingerprints=None) -> str:
    """Contrôle PR #5 (shion_data.tokenizer_hookup.assert_not_historical :
    chemin sous shion/corpus/, nom historique, empreinte SHA-256),
    converti en ValueError testable. Fail-closed : module ou manifeste
    corpus illisible => refus, rien n'est entraîné."""
    try:
        from shion_data.tokenizer_hookup import assert_not_historical
    except ImportError as exc:
        raise ValueError(
            "Corpus refusé : contrôle du corpus historique "
            "indisponible (%s), rien n'est entraîné." % exc) from exc
    try:
        return assert_not_historical(path, data, fingerprints)
    except SystemExit as exc:
        raise ValueError(str(exc)) from None


def _corpus_from_dir(corpus_dir: str) -> str:
    # --corpus-dir explicite ne contourne pas la politique corpus
    # (décision d'Axel, 18 déc. 2026) : le dossier ET chaque fichier
    # .txt passent le contrôle PR #5 avant tout entraînement, et le
    # dossier est vérifié avant même de lister/lire son contenu.
    # Empreintes chargées une fois, fail-closed si le manifeste corpus
    # est illisible.
    try:
        from shion_data.tokenizer_hookup import historical_fingerprints
        fingerprints = historical_fingerprints()
    except ImportError as exc:
        raise ValueError(
            "Corpus refusé : contrôle du corpus historique "
            "indisponible (%s), rien n'est entraîné." % exc) from exc
    except SystemExit as exc:
        raise ValueError(str(exc)) from None
    _assert_not_historical(corpus_dir, data=b"", fingerprints=fingerprints)
    textes = []
    if os.path.isdir(corpus_dir):
        for nom in sorted(os.listdir(corpus_dir)):
            chemin = os.path.join(corpus_dir, nom)
            if nom.endswith(".txt") and os.path.isfile(chemin):
                with open(chemin, "rb") as f:
                    data = f.read()
                _assert_not_historical(chemin, data=data,
                                       fingerprints=fingerprints)
                textes.append(data.decode("utf-8"))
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
                         help="Dossier de .txt explicite, contrôlé contre le "
                              "corpus historique (chemin, nom, empreinte : "
                              "refus fail-closed). Sans défaut : le corpus "
                              "historique shion/corpus/ est déprécié et ne "
                              "doit pas être entraîné ; préférer "
                              "--dataset-jsonl.")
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
    parser.add_argument("--resume-mode", default="exact",
                         choices=("exact", "extend"),
                         help="exact : continuation du run prévu (mêmes poids "
                              "qu'ininterrompu) ; extend : prolongation avec "
                              "un nouveau calendrier LR.")
    parser.add_argument("--tokenizer", default=None, choices=["byte", "bpe"],
                         help="Défaut : celui de la config du preset (byte).")
    parser.add_argument("--merges", default=None,
                         help="bpe_merges.json (obligatoire avec --tokenizer bpe ; "
                              "anciennes fusions mixtes refusées par empreinte).")
    parser.add_argument("--rope", action="store_true",
                         help="Active RoPE (opt-in, défaut désactivé).")
    parser.add_argument("--dataset-jsonl", default=None,
                         help="JSONL synthétique user/assistant ; remplace "
                              "--corpus-dir. Le corpus historique "
                              "shion/corpus/ (déprécié, interdit "
                              "d'entraînement) n'est jamais utilisé "
                              "par ce chemin.")
    parser.add_argument("--regenerate-dataset", action="store_true",
                         help="Régénère le JSONL synthétique (déterministe) "
                              "avant entraînement.")
    parser.add_argument("--dataset-seed", type=int, default=20261220)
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
          val_batches=args.val_batches,
          resume_from=args.resume, resume_mode=args.resume_mode,
          tokenizer_kind=args.tokenizer, merges_path=args.merges,
          dataset_jsonl=args.dataset_jsonl,
          regenerate_dataset=args.regenerate_dataset,
          dataset_seed=args.dataset_seed, eval_tasks_path=args.eval_tasks)
