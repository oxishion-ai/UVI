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

import json
import math
import os
import time
from typing import Dict, Iterator, Optional, Tuple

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
            m[:] = self.beta1 * m + (1.0 - self.beta1) * g
            v[:] = self.beta2 * v + (1.0 - self.beta2) * (g * g)
            m_hat = m / bias1
            v_hat = v / bias2
            params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def flush(self) -> None:
        if not self._memmapped:
            return  # rien à vidanger sur disque : m/v vivent en VRAM/RAM classique
        for arr in list(self.m.values()) + list(self.v.values()):
            arr.flush()


def _safe_name(name: str) -> str:
    return name.replace(".", "_")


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


def _evaluate_loss(params, config, corpus_ids, seq_len, batches, seed):
    """Perte moyenne sur des fenêtres déterministes du corpus donné
    (validation : aucun gradient, graine fixe pour comparer les pas)."""
    rng = np.random.default_rng(seed)
    losses = []
    for ids, targets in iter_microbatches(corpus_ids, seq_len, batches, rng):
        loss, _dlogits, _cache = forward_loss(params, config, ids, targets)
        losses.append(float(loss))
    return sum(losses) / len(losses)


def _save_training_state(path, params, opt, step, config):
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
            "tokenizer": str(getattr(config, "tokenizer", "byte"))}
    arrays["meta_json"] = _np.array([json.dumps(meta)])
    tmp = path + ".tmp.npz"
    _np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _load_training_state(path, params, opt, config) -> int:
    import numpy as _np
    with _np.load(path) as data:
        meta = json.loads(str(data["meta_json"][0]))
        for key in ("name", "vocab_size", "d_model", "n_layer", "use_rope", "tokenizer"):
            expected = getattr(config, key, None)
            if meta.get(key) != expected:
                raise ValueError(
                    "Reprise incompatible : %s=%r dans l'état, %r dans la config"
                    % (key, meta.get(key), expected))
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
    corpus_text: str,
    out_dir: str,
    steps: int = 400,
    seq_len: int = 96,
    grad_accum_steps: int = 4,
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
) -> Dict[str, float]:
    """Boucle d'entraînement complète (Track B : schedule, clipping,
    validation, reprise).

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
    - `save_every` : checkpoint intermédiaire tous les N micro-pas."""
    rng = np.random.default_rng(seed)
    corpus_ids = np.array(tokenizer.encode(corpus_text, add_bos=False), dtype=np.int64)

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
    if resume_from:
        start_step = _load_training_state(resume_from, params, opt, config)
        print("Reprise depuis %s au pas %d" % (resume_from, start_step))

    total_opt_steps = max(1, math.ceil(steps / grad_accum_steps))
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
        opt.lr = lr_at_step(opt.t + 1, total_opt_steps, lr,
                            warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
        opt.step(params, accum_grads)
        accum_grads = zero_like_params(params)
        accum_count = 0

    for step, (ids, targets) in enumerate(
            iter_microbatches(train_ids, seq_len, steps, rng), start=1):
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

        if val_ids is not None and (step % val_every == 0 or step == steps):
            v = _evaluate_loss(params, config, val_ids, seq_len,
                               val_batches, seed=seed + 7919)
            val_losses.append(v)
            print("  validation (pas %d) : perte=%.4f" % (start_step + step, v))

        if save_every and (step % save_every == 0) and step != steps:
            save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config)
            _save_training_state(state_path, params, opt, start_step + step, config)
            print("  -- checkpoint intermédiaire écrit (pas %d)" % (start_step + step))

    if accum_count > 0:
        optimizer_step()
    opt.flush()
    save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config)
    _save_training_state(state_path, params, opt, start_step + steps, config)

    derniers = losses[-log_every:]
    resume = {"perte_initiale": losses[0],
              "perte_finale": sum(derniers) / len(derniers),
              "pas_total": float(start_step + steps),
              "clippings": float(clipped)}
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
            "Aucun corpus .txt trouvé dans %r -- voir shion/corpus/seed_corpus.txt "
            "(fourni avec ce dépôt) ou shion/distill.py pour générer un corpus "
            "de distillation à partir d'un professeur." % corpus_dir
        )
    return "\n".join(textes)


if __name__ == "__main__":
    import argparse

    from .config import PRESETS, get_config

    parser = argparse.ArgumentParser(description="Entraîne un modèle Shion sur un corpus local (auto-supervisé).")
    parser.add_argument("--preset", default="shion-nano", choices=sorted(PRESETS),
                         help="Palier à entraîner (voir config.py).")
    parser.add_argument("--corpus-dir", default=os.path.join(os.path.dirname(__file__), "corpus"))
    parser.add_argument("--out", default=None,
                         help="Dossier de sortie. Défaut : shion/weights/<preset>.")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seq-len", type=int, default=80)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--resume", default=None,
                         help="training_state.npz d'un entraînement précédent.")
    args = parser.parse_args()

    cfg = get_config(args.preset)
    out_dir = args.out or os.path.join(os.path.dirname(__file__), "weights", cfg.name)
    texte = _corpus_from_dir(args.corpus_dir)
    print("Corpus : %d caractères, config=%s (%d paramètres), backend=%s"
          % (len(texte), cfg.name, cfg.param_count(), "GPU (CuPy)" if GPU else "CPU (NumPy)"))
    train(cfg, texte, out_dir, steps=args.steps, seq_len=args.seq_len,
          grad_accum_steps=args.grad_accum, lr=args.lr, save_every=args.save_every,
          warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
          max_grad_norm=args.max_grad_norm, val_fraction=args.val_fraction,
          resume_from=args.resume)
