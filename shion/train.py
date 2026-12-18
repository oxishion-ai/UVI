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

import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from typing import Dict, Iterator, Optional, Tuple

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
    resume_mode: str = "exact",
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
        du corpus et seq_len restent exigées. L'origine du calendrier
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
        "corpus_sha256": _corpus_identity(corpus_text),
        "seq_len": seq_len,
        "grad_accum_steps": grad_accum_steps,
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
                        ("corpus_sha256", "seq_len", "val_fraction",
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
    save_checkpoint(out_dir, {k: to_numpy(v) for k, v in params.items()}, config)
    _save_training_state(state_path, params, opt, start_step + steps, config,
                         rng=rng, accum_grads=accum_grads,
                         accum_count=accum_count, run_meta=run_meta)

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
    parser.add_argument("--resume-mode", default="exact",
                         choices=("exact", "extend"),
                         help="exact : continuation du run prévu (mêmes poids "
                              "qu'ininterrompu) ; extend : prolongation avec "
                              "un nouveau calendrier LR.")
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
          resume_from=args.resume, resume_mode=args.resume_mode)
