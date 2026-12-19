"""Run Micro Track B « v6 » : transfert longueur/composition + rejeu v5.

Adaptation de ``shion_data/v5_run.py`` (PR #10) pour le lot v6.
Contexte : v5 parse 36/40, exécute 32/40, ``vm_faithful`` 0/40 sur le
banc gelé ``6df1784``, validation synthétique 14/24 fidèles ; la copie
exacte courte est acquise mais ne transfère pas aux consignes longues
composées. La v6 noie les mêmes exercices dans des consignes longues
multi-étapes proches du format d'éval, sans entraîner sur l'éval.
Protocole honnête, inchangé dans ses règles :

  1. pool curé d'environ 6 000 exemples : v6 transfert long (4 500 par
     défaut) + rejeu v5 (1 500), synthétiques vérifiés par exécution
     uniquement, chacun disjoint de l'évaluation par empreintes
     (consigne ET trace attendue) ; la v6 est en outre générée en
     excluant les empreintes consigne/code du rejeu v5 ;
  2. doublons de consigne entre v5 et v6 retirés par groupe entier
     (côté v6), splits train/val GROUP-AWARE par version (les paires
     minimales ne sont jamais séparées), puis combinaison et mélange
     déterministe par groupe entier ; identifiants de groupe préfixés
     par la version (``v5:cg5-…`` / ``v6:cg6-…``) ;
  3. entraînement completion-only, batché, bucketing par longueur,
     échantillonnage par époques complètes sans remise, reprise du
     checkpoint v5 (3 époques) par défaut, mêmes fusions BPE ;
     ``--seq-len 0`` (défaut) mesure les longueurs réelles et choisit
     la plus petite longueur (multiple de 16) gardant la fraction
     écartée sous ``--max-skipped-fraction`` — les écartés sont
     comptés, jamais tronqués ;
  4. comptabilité explicite : époques complètes, enregistrements vus,
     jetons supervisés exacts par époque et vus (résumé du trainer) ;
  5. sweep de décodage sur validation synthétique held-out UNIQUEMENT
     (stratifié version × catégorie, n >= 24, jamais sur l'éval) ;
  6. évaluation stratifiée 40 tâches (8 par catégorie) sur le banc
     gelé ``6df1784`` : score BRUT (parse / run / ``vm_faithful`` par
     catégorie) et score SYSTÈME (une réparation après échec de
     parsing) rapportés séparément, jamais fusionnés, taxonomie
     comparée à v5. Le harnais gelé n'expose pas d'indicateur
     structurel : le rapport le dit au lieu d'en inventer un.
Corpus historique jamais lu/entraîné ; éval jamais entraînée ni
utilisée pour choisir le décodage. Aucun checkpoint commité.
Shion reste désactivé par défaut.

Exemple (run complet par défaut, reprise v5, 3 époques complètes) :

    ~/.cache/venv-track-b/bin/python -u -m shion_data.v6_run \
        --out ~/workspace/runs/track-b-v6-micro

Reprise de segment après redémarrage runtime : relancer avec
``--allow-existing-out --resume <out>/training_state.npz --steps <reste>``
(les permutations d'époque sont remélangées à la frontière de segment,
le compte total d'enregistrements vus reste celui du plan).

Voir ``--help`` pour toutes les options. Les imports lourds (NumPy,
moteur, générateurs) sont paresseux : ce module s'importe en
bibliothèque standard seule, ce qui rend ses fonctions de
comptabilité/split testables sur de faux enregistrements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, OrderedDict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

DEFAULT_V6_COUNT = 4500
DEFAULT_V5_COUNT = 1500
BENCH_COMMIT = "6df178484114967a41aed1a474f439f4891c435a"
DEFAULT_MERGES = os.path.join(HERE, "data", "bpe_merges_synthetic.json")
DEFAULT_RESUME = os.path.expanduser(
    "~/workspace/runs/track-b-v5-micro/training_state.npz")
DEFAULT_OUT = os.path.expanduser("~/workspace/runs/track-b-v6-micro")
DEFAULT_EVAL_HARNESS_DIR = os.path.join(
    os.path.dirname(REPO_ROOT), "UVI-eval-frozen-6df1784")
DEFAULT_EVAL_TASKS = os.path.join(
    DEFAULT_EVAL_HARNESS_DIR, "eval_v7", "tasks_public.jsonl")
DEFAULT_EVAL_DIGESTS = os.path.join(HERE, "data", "eval_digests.json")
DEFAULT_EVAL_ANSWERS = os.path.expanduser(
    "~/workspace/repos/UVI-eval-v7-answers-private.jsonl")

# Mêmes prompts que PR #8/#9 (conditioning_run.SAMPLE_PROMPTS), pour que
# les échantillons verbatim soient comparables d'un run à l'autre.
SAMPLE_PROMPTS = [
    "Écris un programme UVI qui affiche les nombres pairs de 1 à 10.",
    "Écris un programme UVI qui compte de 1 à 5 dans `compteur`, "
    "puis affiche `compteur`.",
    "Écris un programme UVI avec une fonction `TriplerSignal` qui "
    "multiplie son argument par 3. Appelle-la avec 14, puis avec 9, "
    "en affichant chaque résultat.",
    "Voici l'état d'entrée, à conserver tel quel au début du "
    "programme :\n```uvi\n@UVI\n@SYNTAX INDENT\nscore = 41\n"
    "vies = 3\nnom = \"Nora\"\n```\nAjoute 6 à `score` uniquement, "
    "puis affiche exactement `nom=<nom> score=<score> vies=<vies>`. "
    "Réponds avec le programme complet en grammaire indentée v7 "
    "(en-tête `@UVI` / `@SYNTAX INDENT`, blocs indentés de quatre "
    "espaces) dans un bloc ```uvi.",
    "Écris un programme UVI qui affiche la somme des multiples de 3 "
    "strictement inférieurs à 30.",
]

# Référence v5 (PR #10, 3 époques complètes, banc gelé 6df1784,
# éval stratifiée 40, brut/système) : voir shion_data/MICRO_V5_RUN.md.
# repair_attempts par catégorie non publiés en v5 (total 4) : None.
V5_BASELINE = {
    "label": "PR #10 v5 (v5 4500 + v4 1500, 3 époques complètes, "
             "banc gelé 6df1784)",
    "bench_commit": BENCH_COMMIT,
    "subset_n": 40,
    "raw": {"parse": 36, "run": 32, "vm_faithful": 0,
            "output_match": 0},
    "system_repair": {"parse": 39, "run": 35, "vm_faithful": 0,
                      "repair_attempts": 4},
    "by_category": {
        "composed_instructions": {"n": 8, "parse": 8, "run": 7,
                                  "vm_faithful": 0,
                                  "system_parse": 8,
                                  "repair_attempts": None},
        "diagnostics": {"n": 8, "parse": 8, "run": 8,
                        "vm_faithful": 0, "system_parse": 8,
                        "repair_attempts": None},
        "ordered_traces": {"n": 8, "parse": 7, "run": 5,
                           "vm_faithful": 0, "system_parse": 7,
                           "repair_attempts": None},
        "state_conservation": {"n": 8, "parse": 7, "run": 6,
                               "vm_faithful": 0, "system_parse": 8,
                               "repair_attempts": None},
        "write_fix_complete": {"n": 8, "parse": 6, "run": 6,
                               "vm_faithful": 0, "system_parse": 8,
                               "repair_attempts": None},
    },
    "taxonomy_raw": {"vm_faithful": 0, "parse_fail": 4,
                     "run_fail_after_parse": 4,
                     "run_ok_not_vm_faithful": 32},
}


# ---------------------------------------------------------------------------
# Petits utilitaires fichiers / comptages
# ---------------------------------------------------------------------------

def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(records: Sequence[dict], path: str) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return _sha256_file(path)


def _write_json(payload: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def counts_by(records: Sequence[dict], *fields: str) -> Dict[str, int]:
    """Comptes déterministes (clés triées) par champ(s), ex.
    ``counts_by(records, "dataset_version", "category")``."""
    counter = Counter(
        "/".join(str(record.get(field) or "?") for field in fields)
        for record in records)
    return {key: counter[key] for key in sorted(counter)}


# ---------------------------------------------------------------------------
# Combinaison v5 (rejeu) + v6 : namespace des groupes, dédup, mélange
# ---------------------------------------------------------------------------

def namespace_records(records: Sequence[dict],
                      version: str) -> List[dict]:
    """Copies des enregistrements étiquetées ``dataset_version`` et
    dont le ``contrast_group`` est préfixé par la version.

    Sans ce préfixe, ``cg5-000001`` v5 et ``cg6-000001`` v6 seraient
    lus comme UN groupe par tout split/contrôle ultérieur. L'id
    d'origine est conservé dans ``contrast_group_original``."""
    out = []
    for record in records:
        copied = dict(record)
        copied["dataset_version"] = version
        group = record.get("contrast_group")
        if group:
            copied["contrast_group_original"] = group
            if not str(group).startswith(version + ":"):
                copied["contrast_group"] = "%s:%s" % (version, group)
        out.append(copied)
    return out


def group_key(record: dict) -> str:
    """Clé de groupe atomique : groupe contrastif, sinon l'id seul."""
    return str(record.get("contrast_group") or record.get("id")
               or id(record))


def group_units(records: Sequence[dict]) -> List[List[dict]]:
    """Regroupe les enregistrements par groupe atomique, dans l'ordre
    de première apparition (les variantes restent voisines)."""
    units: "OrderedDict[str, List[dict]]" = OrderedDict()
    for record in records:
        units.setdefault(group_key(record), []).append(record)
    return list(units.values())


def deterministic_group_shuffle(records: Sequence[dict],
                                seed: int) -> List[dict]:
    """Mélange déterministe par groupe entier : l'ordre des groupes
    change, jamais leur composition ni l'ordre interne des variantes."""
    units = group_units(records)
    random.Random(seed).shuffle(units)
    return [record for unit in units for record in unit]


def drop_cross_version_prompt_duplicates(
        reference: Sequence[dict],
        candidates: Sequence[dict]) -> Tuple[List[dict], dict]:
    """Retire des ``candidates`` (v6) tout GROUPE dont une consigne
    (``prompt_sha256``) existe déjà dans ``reference`` (rejeu v5).

    Groupe entier, jamais une variante seule : une paire contrastive
    cassée enseignerait le contraire du conditionnement. Les
    enregistrements sans empreinte sont gardés et comptés à part.
    Retourne (gardés, statistiques)."""
    reference_prompts = {r["prompt_sha256"] for r in reference
                         if r.get("prompt_sha256")}
    kept: List[dict] = []
    dropped_records = 0
    dropped_groups = 0
    missing_hash = 0
    for unit in group_units(candidates):
        hashes = [r.get("prompt_sha256") for r in unit]
        missing_hash += sum(1 for h in hashes if not h)
        if any(h in reference_prompts for h in hashes if h):
            dropped_records += len(unit)
            dropped_groups += 1
            continue
        kept.extend(unit)
    stats = {
        "reference_prompt_hashes": len(reference_prompts),
        "candidate_records": len(candidates),
        "kept_records": len(kept),
        "dropped_records": dropped_records,
        "dropped_groups": dropped_groups,
        "records_without_prompt_hash": missing_hash,
    }
    return kept, stats


def combine_splits(v5_train: Sequence[dict], v5_val: Sequence[dict],
                   v6_train: Sequence[dict], v6_val: Sequence[dict],
                   seed: int = 0) -> Tuple[List[dict], List[dict]]:
    """Combine les splits déjà group-aware de chaque version.

    Les splits sont faits PAR VERSION (chaque générateur garde ses
    groupes entiers et sa proportion de validation), puis les trains
    sont combinés et mélangés par groupe entier (graine ``seed``),
    les vals de même (graine ``seed + 1``). Aucun enregistrement ne
    change de côté lors de la combinaison."""
    train = deterministic_group_shuffle(
        namespace_records(v5_train, "v5")
        + namespace_records(v6_train, "v6"), seed)
    val = deterministic_group_shuffle(
        namespace_records(v5_val, "v5")
        + namespace_records(v6_val, "v6"), seed + 1)
    return train, val


def assert_groups_intact(train: Sequence[dict],
                         val: Sequence[dict]) -> None:
    """Lève si un groupe contrastif (namespacé) chevauche train/val
    ou si un id apparaît des deux côtés."""
    train_groups = {r["contrast_group"] for r in train
                    if r.get("contrast_group")}
    val_groups = {r["contrast_group"] for r in val
                  if r.get("contrast_group")}
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError(
            "groupes contrastifs à cheval sur train/val : %s"
            % sorted(overlap)[:5])
    train_ids = {r.get("id") for r in train}
    val_ids = {r.get("id") for r in val}
    if train_ids & val_ids:
        raise ValueError("ids présents en train ET val : %s"
                         % sorted(train_ids & val_ids)[:5])


# ---------------------------------------------------------------------------
# Comptabilité jetons / époques
# ---------------------------------------------------------------------------

def _user_assistant(record: dict) -> Tuple[str, str]:
    user = assistant = ""
    for message in record.get("messages", []):
        if message.get("role") == "user":
            user = message.get("content", "")
        elif message.get("role") == "assistant":
            assistant = message.get("content", "")
    if not user or not assistant:
        raise ValueError("enregistrement sans user/assistant : %r"
                         % (record.get("id"),))
    return user.strip(), assistant.strip()


def token_accounting(records: Sequence[dict],
                     encode_raw: Callable[[str], Sequence[int]],
                     seq_len: int) -> dict:
    """Jetons exacts au format completion-only du trainer.

    Reproduit ``shion.train.encode_completion_example`` : prompt
    ``[BOS] + "Q: …\\nR:"``, complétion ``" réponse\\n\\n" + [EOS]``
    encodée séparément, perte sur la complétion seule. Un
    enregistrement est gardé si ``len(prompt)+len(complétion)-1``
    tient dans ``seq_len`` (jamais de troncature). Les sommes de
    jetons portent sur les enregistrements GARDÉS ; ``max_seq_len_needed``
    couvre aussi les écartés. ``encode_raw`` est injecté (BPE réel en
    production, faux encodeur en test)."""
    kept = skipped = 0
    prompt_tokens = supervised_tokens = real_tokens = 0
    max_needed = 0
    by_version: Dict[str, dict] = {}
    for record in records:
        user, assistant = _user_assistant(record)
        n_prompt = 1 + len(encode_raw("Q: %s\nR:" % user))  # + BOS
        n_completion = len(encode_raw(" %s\n\n" % assistant)) + 1  # + EOS
        needed = n_prompt + n_completion - 1
        max_needed = max(max_needed, needed)
        version = str(record.get("dataset_version")
                      or record.get("generator_version") or "?")
        bucket = by_version.setdefault(version, {
            "records": 0, "kept": 0, "skipped_too_long": 0,
            "supervised_tokens_kept": 0})
        bucket["records"] += 1
        if needed > seq_len:
            skipped += 1
            bucket["skipped_too_long"] += 1
            continue
        kept += 1
        prompt_tokens += n_prompt
        supervised_tokens += n_completion
        real_tokens += needed
        bucket["kept"] += 1
        bucket["supervised_tokens_kept"] += n_completion
    return {
        "records": len(records),
        "kept": kept,
        "skipped_too_long": skipped,
        "skipped_fraction": (skipped / len(records)) if records else 0.0,
        "seq_len": seq_len,
        "max_seq_len_needed": max_needed,
        "prompt_tokens_kept": prompt_tokens,
        "supervised_tokens_kept": supervised_tokens,
        "real_tokens_kept": real_tokens,
        "mean_supervised_tokens_per_kept_record": (
            supervised_tokens / kept if kept else 0.0),
        "by_version": {k: by_version[k] for k in sorted(by_version)},
    }


def record_token_lengths(records: Sequence[dict],
                         encode_raw: Callable[[str], Sequence[int]]
                         ) -> List[int]:
    """Longueur requise (``seq_len`` minimal) de chaque enregistrement
    au format completion-only du trainer, même formule que
    ``token_accounting`` : ``len(prompt)+len(complétion)-1``."""
    lengths = []
    for record in records:
        user, assistant = _user_assistant(record)
        n_prompt = 1 + len(encode_raw("Q: %s\nR:" % user))
        n_completion = len(encode_raw(" %s\n\n" % assistant)) + 1
        lengths.append(n_prompt + n_completion - 1)
    return lengths


def choose_seq_len(lengths: Sequence[int],
                   max_skipped_fraction: float = 0.01,
                   step: int = 16, minimum: int = 96) -> dict:
    """Plus petit ``seq_len`` (multiple de ``step``) tel que la
    fraction d'enregistrements écartés (longueur > seq_len) reste
    <= ``max_skipped_fraction``. Mesuré sur les longueurs réelles,
    jamais deviné ; les écartés sont comptés, jamais tronqués."""
    if not lengths:
        raise ValueError("aucune longueur à mesurer")
    if step < 1 or minimum < 1:
        raise ValueError("step/minimum invalides")
    ordered = sorted(lengths)
    allowed = int(max_skipped_fraction * len(ordered))
    # Longueur du (n - allowed)-ième enregistrement : garder tous
    # sauf au plus ``allowed`` plus longs.
    target = ordered[len(ordered) - 1 - allowed] \
        if allowed < len(ordered) else ordered[0]
    seq_len = max(minimum, -(-target // step) * step)
    skipped = sum(1 for n in ordered if n > seq_len)
    return {
        "seq_len": seq_len,
        "records_measured": len(ordered),
        "skipped_at_seq_len": skipped,
        "skipped_fraction": skipped / len(ordered),
        "max_skipped_fraction": max_skipped_fraction,
        "max_length_needed": ordered[-1],
        "median_length": ordered[len(ordered) // 2],
        "step": step,
        "method": "smallest multiple of step keeping skipped "
                  "fraction <= max_skipped_fraction, measured on "
                  "real BPE lengths (train+val)",
    }


def checkpoint_merges_sha256(meta: dict):
    """SHA des fusions BPE déclaré par un ``training_state.npz``.

    Format RÉEL écrit par ``shion.train._save_training_state`` :
    ``meta["config"]["tokenizer_merges_sha256"]`` (config complète),
    PAS à la racine de meta (la racine est le format du meta.json de
    déploiement, ``shion.memory``). Le précontrôle v4 lisait la racine
    et refusait donc tout vrai checkpoint #8 en ``phase`` (complément
    Ylan, issue #1 7851342779). Repli racine toléré pour les anciens
    états/sentinelles, mais un désaccord config vs racine est refusé
    (fail-closed) plutôt que tranché en silence."""
    config = meta.get("config") if isinstance(meta, dict) else None
    from_config = (config.get("tokenizer_merges_sha256")
                   if isinstance(config, dict) else None)
    from_root = meta.get("tokenizer_merges_sha256") \
        if isinstance(meta, dict) else None
    if from_config and from_root and from_config != from_root:
        raise ValueError(
            "checkpoint incohérent : fusions config %s != racine %s"
            % (from_config, from_root))
    return from_config or from_root


def plan_training(kept_train_records: int, batch_size: int,
                  grad_accum: int, epochs: float, seq_len: int,
                  supervised_tokens_per_epoch: int,
                  steps_override: int = 0) -> dict:
    """Plan d'entraînement : micro-lots, pas d'optimiseur, époques.

    ``steps`` compte des MICRO-LOTS de ``batch_size`` enregistrements
    au plus (sémantique ``shion.train.train`` en échantillonnage par
    époques SANS remise) : chaque époque complète exige
    ``ceil(kept / batch_size)`` micro-lots, lot final partiel inclus
    (21 exemples, batch 4 : 6 lots dont un de 1, donc 3 époques =
    18 lots et 63 enregistrements, pas 16 lots / 64 tirages).
    ``complete_epochs`` compte les passages entiers,
    ``partial_epoch_fraction`` le début d'époque suivant. En
    bucketing, le lot partiel (taille ``last_lot_size``) est mélangé
    parmi les lots pleins : pour une époque partielle, le compte
    RÉELLEMENT consommé dépend de sa place (21/4, 5 lots : 17 ou 20,
    revue Ylan PR #9 6416976194). Le plan annonce donc une BORNE
    ``records_seen_min``/``records_seen_max`` (exacte, min == max,
    pour des époques complètes) ; ``records_seen`` reste le maximum
    pour compatibilité et ne doit pas être lu comme un compte réalisé
    quand ``records_seen_exact`` est faux."""
    if kept_train_records <= 0:
        raise ValueError("aucun enregistrement train gardé")
    if batch_size < 1 or grad_accum < 1:
        raise ValueError("batch_size et grad_accum doivent être >= 1")
    lots_per_epoch = -(-kept_train_records // batch_size)
    last_lot_size = kept_train_records - (lots_per_epoch - 1) * batch_size
    if steps_override > 0:
        micro_steps = int(steps_override)
        source = "steps_override"
        complete_epochs, lots_into_epoch = divmod(micro_steps,
                                                 lots_per_epoch)
        lots_into_partial = lots_into_epoch
    else:
        if epochs <= 0:
            raise ValueError("epochs doit être > 0 (ou --steps > 0)")
        source = "epochs"
        complete_epochs = int(math.floor(epochs))
        partial_fraction = epochs - complete_epochs
        partial_records = int(math.ceil(
            partial_fraction * kept_train_records)) \
            if partial_fraction > 0 else 0
        partial_lots = -(-partial_records // batch_size) \
            if partial_records else 0
        micro_steps = complete_epochs * lots_per_epoch + partial_lots
        lots_into_partial = partial_lots
    # Borne du compte consommé : époques complètes exactes ; époque
    # partielle = lots pleins, sauf si le lot partiel (last_lot_size)
    # tombe parmi les lots traversés (bucketing : place aléatoire).
    if lots_into_partial == 0:
        partial_min = partial_max = 0
    elif lots_into_partial >= lots_per_epoch:
        partial_min = partial_max = kept_train_records
    else:
        partial_max = lots_into_partial * batch_size
        partial_min = ((lots_into_partial - 1) * batch_size
                       + last_lot_size)
    records_seen_min = (complete_epochs * kept_train_records
                        + partial_min)
    records_seen_max = (complete_epochs * kept_train_records
                        + partial_max)
    records_seen = records_seen_max
    if source == "steps_override":
        partial_fraction = partial_max / kept_train_records
    epochs_seen = records_seen / kept_train_records
    unique_records = kept_train_records if complete_epochs >= 1 \
        else records_seen
    return {
        "source": source,
        "requested_epochs": epochs,
        "kept_train_records": kept_train_records,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_records": batch_size * grad_accum,
        "micro_steps": micro_steps,
        "micro_steps_per_epoch": lots_per_epoch,
        "last_lot_size": last_lot_size,
        "optimizer_steps": -(-micro_steps // grad_accum),
        "records_seen": records_seen,
        "records_seen_min": records_seen_min,
        "records_seen_max": records_seen_max,
        "records_seen_exact": records_seen_min == records_seen_max,
        "epochs_seen": epochs_seen,
        "epochs_seen_min": records_seen_min / kept_train_records,
        "epochs_seen_max": records_seen_max / kept_train_records,
        "complete_epochs": complete_epochs,
        "partial_epoch_fraction": partial_fraction,
        "expected_unique_records": unique_records,
        "expected_unique_fraction": unique_records
        / kept_train_records,
        "supervised_tokens_per_epoch": supervised_tokens_per_epoch,
        "supervised_tokens_seen_expected": int(round(
            epochs_seen * supervised_tokens_per_epoch)),
        "padded_positions_max": micro_steps * batch_size * seq_len,
        "sampling": "epoch sampling without replacement (trainer), "
                    "length-bucketed batches, partial final lot "
                    "per epoch",
    }


def actual_accounting(summary: dict, plan: dict) -> dict:
    """Réconcilie le résumé du trainer avec le plan.

    Clés du résumé (``shion.train.train``) : ``jetons_supervises_vus``
    (réel), ``jetons_supervises_train`` (par époque gardée),
    ``jetons_vus`` (positions réelles traitées, bucketing inclus),
    ``enregistrements_ignores_*``. Les valeurs absentes restent None,
    jamais inventées."""
    def _num(key):
        value = summary.get(key)
        return None if value is None else float(value)

    supervised_seen = _num("jetons_supervises_vus")
    expected = plan.get("supervised_tokens_seen_expected")
    return {
        "records_seen_planned": plan.get("records_seen"),
        "records_seen_planned_min": plan.get("records_seen_min"),
        "records_seen_planned_max": plan.get("records_seen_max"),
        "records_seen_planned_exact": plan.get(
            "records_seen_exact"),
        "epochs_seen_planned": plan.get("epochs_seen"),
        "optimizer_steps_planned": plan.get("optimizer_steps"),
        "supervised_tokens_seen_expected": expected,
        "supervised_tokens_seen_actual": supervised_seen,
        "supervised_tokens_seen_ratio_actual_over_expected": (
            supervised_seen / expected
            if supervised_seen is not None and expected else None),
        "supervised_tokens_train_per_epoch_actual": _num(
            "jetons_supervises_train"),
        "positions_seen_actual": _num("jetons_vus"),
        "records_ignored_train": _num("enregistrements_ignores_train"),
        "records_ignored_val": _num(
            "enregistrements_ignores_validation"),
        "train_loss_initial": _num("perte_initiale"),
        "train_loss_final": _num("perte_finale"),
        "val_loss_initial": _num("perte_validation_initiale"),
        "val_loss_final": _num("perte_validation_finale"),
    }


# ---------------------------------------------------------------------------
# Sélection sweep (validation synthétique) et éval stratifiée
# ---------------------------------------------------------------------------

def _evenly_spaced(group: Sequence, k: int) -> list:
    """k éléments régulièrement espacés (même méthode que PR #8 pour
    le sous-ensemble d'éval : comparable d'un run à l'autre)."""
    if k <= 0 or not group:
        return []
    k = min(k, len(group))
    if k == 1:
        return [group[0]]
    idx = sorted({round(i * (len(group) - 1) / (k - 1))
                  for i in range(k)})
    return [group[i] for i in idx]


def select_sweep_examples(val_records: Sequence[dict],
                          count: int) -> List[dict]:
    """Échantillon de validation synthétique stratifié
    (version × catégorie), allocation proportionnelle au plus fort
    reste, choix régulièrement espacé dans chaque strate. Déterministe
    à ordre de ``val_records`` donné (déjà mélangé par groupe)."""
    if count <= 0 or not val_records:
        return []
    strata: Dict[Tuple[str, str], List[dict]] = {}
    for record in val_records:
        key = (str(record.get("dataset_version") or "?"),
               str(record.get("category") or "?"))
        strata.setdefault(key, []).append(record)
    total = len(val_records)
    count = min(count, total)
    quotas: Dict[Tuple[str, str], int] = {}
    remainders = []
    for key in sorted(strata):
        exact = count * len(strata[key]) / total
        quotas[key] = int(exact)
        remainders.append((exact - int(exact), key))
    leftover = count - sum(quotas.values())
    for _frac, key in sorted(remainders, reverse=True)[:leftover]:
        quotas[key] += 1
    selected: List[dict] = []
    for key in sorted(strata):
        selected.extend(_evenly_spaced(strata[key], quotas[key]))
    return selected[:count]


def stratified_eval_subset(tasks: Sequence[dict],
                           per_category: int) -> List[dict]:
    """Sous-ensemble d'éval stratifié : ``per_category`` tâches par
    catégorie (8 par défaut, soit 40 sur 5 catégories), régulièrement
    espacées comme en PR #8."""
    by_category: Dict[str, List[dict]] = {}
    for task in tasks:
        by_category.setdefault(str(task["category"]), []).append(task)
    subset: List[dict] = []
    for category in sorted(by_category):
        subset.extend(_evenly_spaced(by_category[category],
                                     per_category))
    return subset


_EVAL_KEYS = ("passed", "vm_faithful", "fully_verified", "parse",
              "run", "output_match")


def summarize_eval(results: Sequence[Tuple[dict, dict]]) -> dict:
    """Agrège des (tâche, résultat harnais) : totaux + par catégorie,
    parse / run / vm_faithful toujours séparés."""
    by_category: Dict[str, dict] = {}
    totals = {"n": len(results)}
    for key in _EVAL_KEYS:
        totals[key] = 0
    totals["parse_valid"] = 0
    for task, result in results:
        entry = by_category.setdefault(
            str(task["category"]),
            dict({"n": 0}, **{key: 0 for key in _EVAL_KEYS}))
        entry["n"] += 1
        for key in _EVAL_KEYS:
            hit = bool(result.get(key))
            entry[key] += hit
            totals[key] += hit
    totals["parse_valid"] = totals["parse"]
    totals["by_category"] = {k: by_category[k]
                             for k in sorted(by_category)}
    return totals


def classify_failure(result: dict) -> str:
    """Taxonomie mutuellement exclusive d'UN résultat d'éval.

    Ordre : fidèle d'abord, puis le premier étage qui casse
    (parse -> run -> fidélité VM malgré une exécution propre)."""
    if result.get("vm_faithful"):
        return "vm_faithful"
    if not result.get("parse"):
        return "parse_fail"
    if not result.get("run"):
        return "run_fail_after_parse"
    return "run_ok_not_vm_faithful"


def failure_taxonomy(details: Sequence[dict]) -> dict:
    """Taxonomie brute + réparation, totale et par catégorie.

    ``details`` : dicts avec ``category``, ``raw`` / ``system``
    (résultats harnais), ``repair_attempted``. Brut et système restent
    séparés ; la réparation est comptée pour ce qu'elle récupère
    (parse) et ce qu'elle ne récupère pas."""
    raw = Counter()
    system = Counter()
    by_category: Dict[str, dict] = {}
    repair = {"attempted": 0, "parse_recovered": 0,
              "still_parse_fail": 0, "system_vm_faithful_after_repair": 0}
    for detail in details:
        raw_bucket = classify_failure(detail["raw"])
        system_bucket = classify_failure(detail["system"])
        raw[raw_bucket] += 1
        system[system_bucket] += 1
        entry = by_category.setdefault(str(detail["category"]), {
            "n": 0, "raw": Counter(), "repair_attempted": 0})
        entry["n"] += 1
        entry["raw"][raw_bucket] += 1
        if detail.get("repair_attempted"):
            repair["attempted"] += 1
            entry["repair_attempted"] += 1
            if detail["system"].get("parse"):
                repair["parse_recovered"] += 1
            else:
                repair["still_parse_fail"] += 1
            if detail["system"].get("vm_faithful"):
                repair["system_vm_faithful_after_repair"] += 1
    buckets = ("vm_faithful", "parse_fail", "run_fail_after_parse",
               "run_ok_not_vm_faithful")
    return {
        "n": len(details),
        "raw": {b: raw.get(b, 0) for b in buckets},
        "system_repair": {b: system.get(b, 0) for b in buckets},
        "repair": repair,
        "by_category": {
            cat: {"n": e["n"],
                  "raw": {b: e["raw"].get(b, 0) for b in buckets},
                  "repair_attempted": e["repair_attempted"]}
            for cat, e in sorted(by_category.items())},
    }


def compare_to_v5(eval_report: dict) -> dict:
    """Deltas vs v5 PR #10 (même sous-ensemble stratifié 40, même banc
    gelé 6df1784 ; le réglage de décodage, choisi sur validation
    synthétique, peut différer — le delta n'est donc pas attribuable
    au seul modèle)."""
    raw = eval_report.get("raw", {})
    system = eval_report.get("system_repair", {})
    base = V5_BASELINE
    per_category = {}
    for category, base_cat in sorted(base["by_category"].items()):
        current = raw.get("by_category", {}).get(category, {})
        per_category[category] = {
            "n": current.get("n", 0),
            "parse": current.get("parse", 0),
            "parse_delta_vs_v5": current.get("parse", 0)
            - base_cat["parse"],
            "run": current.get("run", 0),
            "run_delta_vs_v5": current.get("run", 0) - base_cat["run"],
            "vm_faithful": current.get("vm_faithful", 0),
            "vm_faithful_delta_vs_v5": current.get("vm_faithful", 0)
            - base_cat["vm_faithful"],
        }
    taxonomy = eval_report.get("taxonomy", {}).get("raw", {})
    return {
        "baseline": base,
        "caveat": "same stratified 40 subset and frozen bench "
                  "6df1784 as PR #10 v5; decoding settings are chosen "
                  "on synthetic validation and may differ, so deltas "
                  "are not attributable to the model alone",
        "raw_parse_delta": raw.get("parse", 0) - base["raw"]["parse"],
        "raw_run_delta": raw.get("run", 0) - base["raw"]["run"],
        "raw_vm_faithful_delta": raw.get("vm_faithful", 0)
        - base["raw"]["vm_faithful"],
        "raw_output_match_delta": raw.get("output_match", 0)
        - base["raw"]["output_match"],
        "system_parse_delta": system.get("parse", 0)
        - base["system_repair"]["parse"],
        "system_run_delta": system.get("run", 0)
        - base["system_repair"]["run"],
        "system_vm_faithful_delta": system.get("vm_faithful", 0)
        - base["system_repair"]["vm_faithful"],
        "repair_attempts_delta": eval_report.get("repair_attempts", 0)
        - base["system_repair"]["repair_attempts"],
        "taxonomy_raw_delta": {
            bucket: taxonomy.get(bucket, 0)
            - base["taxonomy_raw"].get(bucket, 0)
            for bucket in sorted(base["taxonomy_raw"])},
        "by_category": per_category,
    }


# ---------------------------------------------------------------------------
# Résumé markdown (depuis le rapport JSON, tolérant aux phases absentes)
# ---------------------------------------------------------------------------

def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return ("%.*f" % (digits, value)).rstrip("0").rstrip(".") \
            if abs(value) < 1000 else "%.0f" % value
    return str(value)


def render_markdown(report: dict) -> str:
    """Résumé markdown du run : données, comptabilité, sweep, éval
    brut/système par catégorie, taxonomie vs v5, échantillons
    verbatim. Ne lit que le dict rapport (même contenu que le JSON)."""
    lines: List[str] = []
    cfg = report.get("config", {})
    phases = report.get("phases", {})
    lines.append("# Run Micro Track B v6 — copie exacte v6 + "
                 "rejeu v5, completion-only")
    lines.append("")
    lines.append("Reprise : `%s` · fusions BPE : `%s` · sortie : `%s`"
                 % (cfg.get("resume_resolved") or "fresh (de zéro)",
                    cfg.get("merges"), cfg.get("out")))
    lines.append("")

    dataset = phases.get("dataset")
    if dataset:
        lines.append("## Données")
        lines.append("")
        lines.append("| Jeu | Générés | Après dédup croisée | Train | "
                     "Val |")
        lines.append("|---|---:|---:|---:|---:|")
        for version in ("v6", "v5"):
            part = dataset.get(version, {})
            lines.append("| %s | %s | %s | %s | %s |" % (
                version, _fmt(part.get("generated")),
                _fmt(part.get("after_cross_dedup")),
                _fmt(part.get("train_records")),
                _fmt(part.get("val_records"))))
        combined = dataset.get("combined", {})
        lines.append("| **combiné** | | | **%s** | **%s** |"
                     % (_fmt(combined.get("train_records")),
                        _fmt(combined.get("val_records"))))
        lines.append("")
        overlap = dataset.get("eval_overlap_combined", {})
        lines.append("Recouvrement éval (combiné) : consignes %s, "
                     "traces attendues %s. Doublons de consigne v6 "
                     "retirés par groupe : %s enregistrements."
                     % (_fmt(overlap.get("prompt_overlap")),
                        _fmt(overlap.get("expected_output_overlap")),
                        _fmt(dataset.get("cross_dedup", {})
                             .get("dropped_records"))))
        lines.append("")

    accounting = phases.get("accounting")
    if accounting:
        plan = accounting.get("plan", {})
        actual = accounting.get("actual", {})
        tokens = accounting.get("train_tokens", {})
        lines.append("## Comptabilité entraînement")
        lines.append("")
        lines.append("- Enregistrements train gardés : %s "
                     "(écartés > seq_len : %s, max requis %s)"
                     % (_fmt(tokens.get("kept")),
                        _fmt(tokens.get("skipped_too_long")),
                        _fmt(tokens.get("max_seq_len_needed"))))
        lines.append("- Jetons supervisés par époque : %s"
                     % _fmt(tokens.get("supervised_tokens_kept")))
        lines.append("- Plan : %s micro-lots batch %s × accum %s "
                     "(lot effectif %s), %s pas d'optimiseur, "
                     "%s enregistrements vus = %s époques "
                     "(couverture unique attendue %s, époques "
                     "sans remise)"
                     % (_fmt(plan.get("micro_steps")),
                        _fmt(plan.get("batch_size")),
                        _fmt(plan.get("grad_accum")),
                        _fmt(plan.get("effective_batch_records")),
                        _fmt(plan.get("optimizer_steps")),
                        _fmt(plan.get("records_seen")),
                        _fmt(plan.get("epochs_seen")),
                        _fmt(plan.get("expected_unique_fraction"))))
        lines.append("- LR : pic %s, warmup %s pas d'optimiseur, "
                     "cosinus vers %s × pic"
                     % (_fmt(cfg.get("lr"), 6),
                        _fmt(cfg.get("warmup_steps")),
                        _fmt(cfg.get("min_lr_ratio"))))
        if actual:
            lines.append("- Réel : jetons supervisés vus %s "
                         "(attendus %s), positions %s, perte val "
                         "completion-only %s → %s"
                         % (_fmt(actual.get(
                                "supervised_tokens_seen_actual")),
                            _fmt(actual.get(
                                "supervised_tokens_seen_expected")),
                            _fmt(actual.get("positions_seen_actual")),
                            _fmt(actual.get("val_loss_initial")),
                            _fmt(actual.get("val_loss_final"))))
        lines.append("")

    sweep = phases.get("decoding_sweep")
    if sweep:
        lines.append("## Décodage (sweep validation synthétique, "
                     "n=%s)" % _fmt(sweep.get("examples")))
        lines.append("")
        lines.append("| Réglage | Fidèles | Parse | Répétition |")
        lines.append("|---|---:|---:|---:|")
        for result in sweep.get("results", []):
            lines.append("| %s | %s/%s | %s/%s | %s |" % (
                result.get("label"), _fmt(result.get("faithful")),
                _fmt(result.get("n")), _fmt(result.get("parse")),
                _fmt(result.get("n")),
                _fmt(result.get("mean_repetition"))))
        lines.append("")
        lines.append("Choisi : **%s**" % sweep.get("chosen_label"))
        lines.append("")

    evaluation = report.get("eval")
    if evaluation:
        raw = evaluation.get("raw", {})
        system = evaluation.get("system_repair", {})
        lines.append("## Éval stratifiée %s — brut vs système "
                     "(réparation séparée)"
                     % _fmt(evaluation.get("subset_n")))
        lines.append("")
        lines.append("| Catégorie | Brut parse | Brut run | Brut "
                     "`vm_faithful` | Système parse | Système "
                     "`vm_faithful` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for category in sorted(raw.get("by_category", {})):
            r = raw["by_category"][category]
            s = system.get("by_category", {}).get(category, {})
            lines.append("| %s | %s/%s | %s/%s | %s/%s | %s/%s | "
                         "%s/%s |" % (
                             category, r.get("parse"), r.get("n"),
                             r.get("run"), r.get("n"),
                             r.get("vm_faithful"), r.get("n"),
                             s.get("parse"), s.get("n"),
                             s.get("vm_faithful"), s.get("n")))
        lines.append("| **Total** | **%s/%s** | **%s/%s** | "
                     "**%s/%s** | **%s/%s** | **%s/%s** |" % (
                         raw.get("parse"), raw.get("n"),
                         raw.get("run"), raw.get("n"),
                         raw.get("vm_faithful"), raw.get("n"),
                         system.get("parse"), system.get("n"),
                         system.get("vm_faithful"), system.get("n")))
        lines.append("")
        taxonomy = evaluation.get("taxonomy", {})
        lines.append("Taxonomie brute : %s. Réparations : %s "
                     "tentées, %s parse récupérés, %s échecs "
                     "persistants."
                     % (json.dumps(taxonomy.get("raw", {}),
                                   ensure_ascii=False),
                        _fmt(taxonomy.get("repair", {})
                             .get("attempted")),
                        _fmt(taxonomy.get("repair", {})
                             .get("parse_recovered")),
                        _fmt(taxonomy.get("repair", {})
                             .get("still_parse_fail"))))
        comparison = evaluation.get("v5_comparison", {})
        if comparison:
            lines.append("")
            lines.append("Vs v5 PR #10, banc gelé 6df1784 (brut "
                         "36/40 parse, 25/40 run, 0/40 "
                         "`vm_faithful`, `output_match` 0/40) : "
                         "parse %+d, run %+d, `vm_faithful` %+d, "
                         "`output_match` %+d ; système parse %+d, "
                         "run %+d, réparations %+d. %s"
                         % (comparison.get("raw_parse_delta", 0),
                            comparison.get("raw_run_delta", 0),
                            comparison.get("raw_vm_faithful_delta", 0),
                            comparison.get(
                                "raw_output_match_delta", 0),
                            comparison.get("system_parse_delta", 0),
                            comparison.get("system_run_delta", 0),
                            comparison.get("repair_attempts_delta", 0),
                            comparison.get("caveat", "")))
        lines.append("")

    samples = report.get("samples")
    if samples:
        lines.append("## Échantillons verbatim (décodage choisi)")
        lines.append("")
        for sample in samples:
            lines.append("Prompt : « %s »" % sample.get("prompt"))
            lines.append("")
            lines.append("````")
            lines.append(str(sample.get("response", "")))
            lines.append("````")
            lines.append("")

    if report.get("total_seconds") is not None:
        lines.append("Durée totale : %s s. Aucun checkpoint commité, "
                     "Shion désactivé par défaut."
                     % _fmt(report.get("total_seconds"), 1))
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shion_data.v6_run",
        description="Run Micro Track B v6 : copie exacte v6 + "
                    "rejeu v5, "
                    "completion-only, sweep sur validation "
                    "synthétique, éval stratifiée 40 brut vs "
                    "réparation, rapport JSON + markdown.")
    data = parser.add_argument_group("données")
    data.add_argument("--v6-count", type=int, default=DEFAULT_V6_COUNT,
                      help="exemples v6 copie exacte (défaut "
                           "%(default)s ; 0 = désactiver v6)")
    data.add_argument("--v5-count", type=int, default=DEFAULT_V5_COUNT,
                      help="exemples v5 en rejeu (défaut %(default)s "
                           "; 0 = désactiver le rejeu)")
    data.add_argument("--v6-dataset-seed", type=int, default=None,
                      help="graine v6 (défaut : DEFAULT_SEED du "
                           "générateur v6)")
    data.add_argument("--v5-dataset-seed", type=int, default=None,
                      help="graine v5 (défaut : DEFAULT_SEED du "
                           "générateur v5)")
    data.add_argument("--val-fraction", type=float, default=0.1,
                      help="fraction validation par version, split "
                           "group-aware (défaut %(default)s)")
    data.add_argument("--seed", type=int, default=0,
                      help="graine split/mélange/entraînement "
                           "(défaut %(default)s)")

    train = parser.add_argument_group("entraînement")
    train.add_argument("--epochs", type=float, default=3.0,
                       help="époques complètes visées sur le train "
                            "gardé (défaut %(default)s ; ignoré si "
                            "--steps)")
    train.add_argument("--steps", type=int, default=0,
                       help="micro-lots explicites (0 = déduire de "
                            "--epochs)")
    train.add_argument("--seq-len", type=int, default=0,
                       help="longueur max de séquence ; 0 (défaut) = "
                            "mesurée sur les longueurs BPE réelles, "
                            "plus petite valeur gardant la fraction "
                            "écartée sous --max-skipped-fraction")
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--grad-accum", type=int, default=2)
    train.add_argument("--lr", type=float, default=3e-4,
                       help="LR de pic (défaut %(default)s)")
    train.add_argument("--warmup-steps", type=int, default=50,
                       help="warmup en pas d'OPTIMISEUR")
    train.add_argument("--min-lr-ratio", type=float, default=0.1,
                       help="plancher cosinus = ratio × pic")
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--val-batches", type=int, default=128,
                       help="enregistrements val par mesure de perte")
    train.add_argument("--val-every", type=int, default=500,
                       help="micro-lots entre mesures de perte val")
    train.add_argument("--log-every", type=int, default=100)
    train.add_argument("--save-every", type=int, default=250,
                       help="micro-lots entre checkpoints (0 = fin "
                            "seulement)")
    train.add_argument("--max-skipped-fraction", type=float,
                       default=0.01,
                       help="fraction max d'enregistrements écartés "
                            "pour longueur (défaut %(default)s) ; "
                            "pilote aussi le choix auto de --seq-len")

    ckpt = parser.add_argument_group("checkpoint / sorties")
    ckpt.add_argument("--resume", default=None,
                      help="training_state.npz à continuer (défaut : "
                           "checkpoint v5 3 époques)")
    ckpt.add_argument("--fresh", action="store_true",
                      help="départ de zéro (ignore --resume)")
    ckpt.add_argument("--resume-mode",
                      choices=("exact", "extend", "phase"),
                      default=None,
                      help="mode de reprise transmis au trainer : "
                           "phase = transition déclarée (nouveau "
                           "pool, parcours documenté par défaut "
                           "depuis le checkpoint v5), exact = "
                           "continuation stricte du run prévu, "
                           "extend = prolongation assumée ; "
                           "défaut : phase si reprise, exact sinon")
    ckpt.add_argument("--merges", default=DEFAULT_MERGES,
                      help="fusions BPE (défaut : "
                           "shion_data/data/bpe_merges_synthetic.json)")
    ckpt.add_argument("--out", default=DEFAULT_OUT,
                      help="dossier du run, hors dépôt (défaut : "
                           "~/workspace/runs/track-b-v6-micro)")
    ckpt.add_argument("--allow-existing-out", action="store_true",
                      help="autoriser un --out contenant déjà un "
                           "checkpoint (sinon refus, anti-écrasement)")
    ckpt.add_argument("--skip-train", action="store_true",
                      help="sweep + éval sur le checkpoint déjà dans "
                           "--out, sans entraîner")

    ev = parser.add_argument_group("décodage / évaluation")
    ev.add_argument("--sweep-examples", type=int, default=32,
                    help="exemples de validation synthétique du sweep")
    ev.add_argument("--max-new-tokens", type=int, default=160)
    ev.add_argument("--eval-per-category", type=int, default=8,
                    help="tâches d'éval par catégorie (8 = 40 au "
                         "total sur 5 catégories)")
    ev.add_argument("--eval-tasks", default=DEFAULT_EVAL_TASKS,
                    help="tasks_public.jsonl du harnais d'éval")
    ev.add_argument("--eval-answers", default=DEFAULT_EVAL_ANSWERS,
                    help="réponses privées d'éval (vm_faithful)")
    ev.add_argument("--eval-harness-dir",
                    default=DEFAULT_EVAL_HARNESS_DIR,
                    help="checkout du harnais gelé "
                           "(../UVI-eval-frozen-6df1784)")
    ev.add_argument("--skip-eval", action="store_true",
                    help="pas de notation d'évaluation (sweep et "
                         "échantillons seulement) ; le filtre de "
                         "disjonction reste toujours appliqué, "
                         "contre le jeu figé épinglé (SHA + 200 "
                         "tâches) ou les empreintes commitées")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validations bon marché, avant tout import lourd/génération."""
    if args.v6_count < 0 or args.v5_count < 0:
        raise ValueError("--v6-count/--v5-count doivent être >= 0")
    if args.v6_count == 0 and args.v5_count == 0:
        raise ValueError("au moins un de --v6-count/--v5-count > 0")
    if not 0.0 <= args.val_fraction < 1.0:
        raise ValueError("--val-fraction doit être dans [0, 1)")
    if args.steps < 0:
        raise ValueError("--steps doit être >= 0")
    if args.steps == 0 and args.epochs <= 0:
        raise ValueError("--epochs doit être > 0 (ou --steps > 0)")
    if args.seq_len < 0 or args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("--seq-len/--batch-size/--grad-accum "
                         "invalides")
    if args.lr <= 0 or args.warmup_steps < 0:
        raise ValueError("--lr doit être > 0, --warmup-steps >= 0")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("--min-lr-ratio doit être dans [0, 1]")
    if not 0.0 <= args.max_skipped_fraction <= 1.0:
        raise ValueError("--max-skipped-fraction doit être dans [0, 1]")
    if args.sweep_examples < 1 or args.max_new_tokens < 1:
        raise ValueError("--sweep-examples/--max-new-tokens >= 1")
    if args.eval_per_category < 1:
        raise ValueError("--eval-per-category doit être >= 1")
    if getattr(args, "resume_mode", None) not in \
            (None, "exact", "extend", "phase"):
        raise ValueError("--resume-mode doit être exact|extend|phase")


def resolve_resume(args: argparse.Namespace) -> Optional[str]:
    """Checkpoint à continuer, ou None si départ de zéro.

    Défaut : le checkpoint v5 (3 époques complètes). ``--fresh`` (ou
    ``--resume ""``) force le départ de zéro."""
    if getattr(args, "fresh", False):
        return None
    resume = getattr(args, "resume", None)
    if resume is None:
        return DEFAULT_RESUME
    return os.path.expanduser(resume) or None


EXPECTED_HARNESS_MODULES = ("eval_v7.harness", "eval_v7.constrained",
                            "eval_v7.generator")


def harness_identity(harness_dir: str) -> dict:
    """Provenance du harnais RÉELLEMENT importé (revue Ylan PR #11).

    L'identité est liée aux modules présents dans ``sys.modules``
    (``eval_v7.harness`` et ses dépendances ``constrained`` /
    ``generator``) : chemin réel du fichier chargé (``__file__``) et
    SHA-256 de ses octets. Elle ne scanne JAMAIS ``harness_dir`` à la
    place : si le module importé vient d'ailleurs (copie modifiée,
    autre entrée ``sys.path``, module déjà en cache), l'écart est
    rapporté tel quel (``loaded_matches_declared_dir`` faux, fichier
    réel listé) au lieu d'étiqueter le checkout annoncé. Si aucun
    module harnais n'est chargé, aucune empreinte n'est inventée.
    """
    import subprocess
    declared = os.path.realpath(harness_dir)
    loaded = []
    for name in EXPECTED_HARNESS_MODULES:
        module = sys.modules.get(name)
        path = getattr(module, "__file__", None) if module else None
        if not path:
            continue
        real = os.path.realpath(path)
        entry = {"name": name, "file": real, "sha256": None,
                 "in_declared_harness_dir": real.startswith(
                     declared + os.sep)}
        try:
            with open(real, "rb") as handle:
                entry["sha256"] = hashlib.sha256(
                    handle.read()).hexdigest()
        except OSError:
            pass
        loaded.append(entry)
    digest = None
    if loaded and all(e["sha256"] for e in loaded):
        agg = hashlib.sha256()
        for entry in sorted(loaded, key=lambda e: e["name"]):
            agg.update(entry["name"].encode("utf-8"))
            agg.update(bytes.fromhex(entry["sha256"]))
        digest = agg.hexdigest()
    git_head = None
    harness_entry = next((e for e in loaded
                          if e["name"] == "eval_v7.harness"), None)
    if harness_entry:
        try:
            proc = subprocess.run(
                ["git", "-C", os.path.dirname(harness_entry["file"]),
                 "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10)
            if proc.returncode == 0:
                git_head = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "bench_tasks_commit": BENCH_COMMIT,
        "harness_dir": harness_dir,
        "harness_git_head": git_head,
        "harness_files_sha256": digest,
        "loaded_modules": loaded,
        "missing_modules": [name for name in EXPECTED_HARNESS_MODULES
                            if name not in
                            {e["name"] for e in loaded}],
        "loaded_matches_declared_dir": bool(loaded) and all(
            e["in_declared_harness_dir"] for e in loaded)
        and len(loaded) == len(EXPECTED_HARNESS_MODULES),
    }


def assert_harness_matches_declared(harness_dir: str) -> dict:
    """Contrôle fail-closed juste après l'import du harnais
    (revue Ylan PR #11, 6420248833).

    À appeler immédiatement après ``from eval_v7.harness import …``,
    avant tout scoring : si les modules ``eval_v7.*`` réellement
    chargés ne proviennent pas tous du checkout demandé (module déjà
    en cache, autre entrée ``sys.path`` prioritaire, module manquant),
    refuse de produire un rapport comparable plutôt que d'étiqueter
    le checkout annoncé. L'erreur nomme les chemins réels vs demandé.
    Retourne l'identité vérifiée, à réutiliser telle quelle dans le
    rapport (pas de recalcul ultérieur qui pourrait diverger)."""
    identity = harness_identity(harness_dir)
    if identity["loaded_matches_declared_dir"]:
        return identity
    real = ", ".join(
        "%s=%s" % (e["name"], e["file"])
        for e in identity["loaded_modules"]) or "(aucun module chargé)"
    raise RuntimeError(
        "harnais importé != checkout demandé : refus de produire un "
        "rapport comparable. Checkout demandé : %s ; modules "
        "réellement chargés : %s ; modules manquants : %s"
        % (os.path.realpath(harness_dir), real,
           ", ".join(identity["missing_modules"]) or "(aucun)"))


def resolve_resume_mode(args: argparse.Namespace,
                        resume: Optional[str]) -> str:
    """Mode de reprise effectif, explicite et contrôlé ici.

    Le parcours documenté par défaut reprend le checkpoint v5
    (pool v5+v4) vers le pool v6 transfert + rejeu v5 :
    c'est une transition de phase déclarée, jamais une reprise
    exacte. Sans reprise, ``exact`` (sans objet). Un mode explicite
    est toujours honoré tel quel, ``exact`` n'est pas affaibli."""
    mode = getattr(args, "resume_mode", None)
    if mode is not None:
        if mode not in ("exact", "extend", "phase"):
            raise ValueError(
                "--resume-mode doit être exact|extend|phase, pas %r"
                % (mode,))
        return mode
    return "phase" if resume else "exact"


def resolve_eval_filter_source(eval_tasks: str) -> str:
    """Source d'empreintes du filtre de disjonction, toujours épinglée.

    Si le fichier public ``--eval-tasks`` existe, il est utilisé et
    devra passer le contrôle SHA + 200 tâches du jeu figé (un fichier
    tronqué est refusé, jamais un filtre partiel silencieux). Sinon
    les empreintes publiques commitées font foi : ``--skip-eval`` ne
    désactive que la notation, jamais le filtre des données."""
    if eval_tasks and os.path.isfile(eval_tasks):
        return eval_tasks
    return DEFAULT_EVAL_DIGESTS


# ---------------------------------------------------------------------------
# Orchestration (imports lourds paresseux)
# ---------------------------------------------------------------------------

def _build_manifest(module, stats, seed, file_sha, eval_info, extra):
    """build_manifest des générateurs v5/v6 (API miroir), en ne
    passant que les paramètres que la signature accepte."""
    import inspect
    params = inspect.signature(module.build_manifest).parameters
    kwargs = {}
    if "extra" in params:
        kwargs["extra"] = extra
    manifest = module.build_manifest(stats, seed, file_sha, eval_info,
                                     **kwargs)
    if "extra" not in params and isinstance(manifest, dict):
        manifest.update(extra)
    return manifest


def _generate_version(module, count, seed_arg, prompt_hashes,
                      output_hashes, exclude_prompt_hashes=None,
                      exclude_code_hashes=None):
    """(records, stats, seed résolue) pour un générateur v5/v6."""
    seed = seed_arg if seed_arg is not None else getattr(
        module, "DEFAULT_SEED", 0)
    if count == 0:
        return [], {"accepted": 0, "by_category": {},
                    "by_subcategory": {}}, seed
    quotas = module.scaled_quotas(count)
    kwargs = {}
    if exclude_prompt_hashes is not None:
        kwargs["exclude_prompt_hashes"] = exclude_prompt_hashes
    if exclude_code_hashes is not None:
        kwargs["exclude_code_hashes"] = exclude_code_hashes
    records, stats = module.generate_dataset(
        seed=seed, quotas=quotas,
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes, **kwargs)
    return records, stats, seed


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    sys.path.insert(0, REPO_ROOT)

    args.merges = os.path.expanduser(args.merges)
    args.out = os.path.expanduser(args.out)
    args.eval_tasks = os.path.expanduser(args.eval_tasks)
    args.eval_answers = os.path.expanduser(args.eval_answers)
    args.eval_harness_dir = os.path.expanduser(args.eval_harness_dir)
    resume = resolve_resume(args)
    resume_mode = resolve_resume_mode(args, resume)

    # Pré-vol bon marché, avant la génération coûteuse.
    if not os.path.isfile(args.merges):
        parser.error("fusions BPE introuvables : %s" % args.merges)
    if resume and not args.skip_train and not os.path.isfile(resume):
        parser.error("checkpoint de reprise introuvable : %s "
                     "(ou --fresh)" % resume)
    if resume and os.path.abspath(os.path.dirname(resume)) == \
            os.path.abspath(args.out) and not args.allow_existing_out:
        # Reprise de segment dans le même dossier : autorisée
        # seulement explicitement (--allow-existing-out), sinon on
        # protégerait le checkpoint source d'un écrasement.
        parser.error("--out est le dossier du checkpoint de reprise "
                     "(%s) : ajouter --allow-existing-out pour une "
                     "reprise de segment" % args.out)
    if not args.skip_train and not args.allow_existing_out and \
            os.path.isfile(os.path.join(args.out, "meta.json")):
        parser.error("--out contient déjà un checkpoint : %s "
                     "(--allow-existing-out pour écraser)" % args.out)
    eval_tasks_present = os.path.isfile(args.eval_tasks)
    # Filtre de disjonction TOUJOURS épinglé, même avec --skip-eval
    # ou sans fichier public : empreintes commitées en repli, refus
    # fail-closed de toute source non conforme (revue Ylan PR #11,
    # garde-fous du lanceur #10 portés).
    eval_filter_source = resolve_eval_filter_source(args.eval_tasks)
    if not os.path.isfile(eval_filter_source):
        parser.error("source d'empreintes d'éval introuvable : %s "
                     "(filtre de disjonction impossible)"
                     % eval_filter_source)
    if not args.skip_eval:
        if not eval_tasks_present:
            parser.error("tâches d'éval introuvables : %s"
                         % args.eval_tasks)
        if not os.path.isdir(args.eval_harness_dir):
            parser.error("harnais d'éval introuvable : %s"
                         % args.eval_harness_dir)
        if not os.path.isfile(args.eval_answers):
            parser.error("réponses d'éval introuvables : %s "
                         "(vm_faithful impossible sans elles)"
                         % args.eval_answers)
    os.makedirs(args.out, exist_ok=True)

    import numpy as np
    from dataclasses import replace

    from shion.bpe import ByteBPE
    from shion.config import MICRO, config_from_meta
    from shion.engine import ShionEngine
    from shion.memory import load_meta
    from shion.train import train
    from shion_data import synthetic_v5, synthetic_v6
    from shion_data.decoding import (default_grid, engine_backend,
                                     repair_generate, sweep_decoding)
    from shion_data.synthetic import (assert_pinned_eval_source,
                                    load_eval_digests,
                                    overlap_counts)

    config = vars(args).copy()
    config["resume_resolved"] = resume
    config["resume_mode_resolved"] = resume_mode
    report = {"config": config, "phases": {}}
    t_all = time.time()

    bpe = ByteBPE.load(args.merges)
    report["phases"]["bpe"] = {"vocab_size": bpe.vocab_size,
                               "merges_sha256": bpe.merges_sha256(),
                               "source": args.merges}
    print("BPE: vocab %d sha %s" % (bpe.vocab_size,
                                    bpe.merges_sha256()), flush=True)
    if resume and not args.skip_train:
        # Compatibilité reprise vérifiée AVANT de générer/entraîner :
        # mêmes fusions, même vocabulaire, même architecture nommée.
        with np.load(resume) as data:
            meta = json.loads(str(data["meta_json"][0]))
        declared_merges = checkpoint_merges_sha256(meta)
        if declared_merges != bpe.merges_sha256():
            raise ValueError(
                "reprise incompatible : fusions du checkpoint %s, "
                "fusions demandées %s"
                % (declared_merges, bpe.merges_sha256()))
        report["phases"]["resume_meta"] = meta
        print("Reprise : %s (pas %s)" % (resume, meta), flush=True)

    # 1. Données v5 (rejeu) + v6, disjonction éval par empreintes.
    # Le rejeu v5 est généré d'abord ; la v6 exclut ensuite ses
    # empreintes consigne/code, pour un pool sans doublon.
    t0 = time.time()
    assert_pinned_eval_source(eval_filter_source)
    prompt_hashes, output_hashes, n_eval = load_eval_digests(
        eval_filter_source)
    if n_eval != 200 or len(prompt_hashes) != 200 \
            or not output_hashes:
        raise ValueError(
            "filtre éval refusé : %d tâches / %d empreintes de "
            "consigne / %d de trace, attendu le jeu figé de 200 "
            "tâches avec traces"
            % (n_eval, len(prompt_hashes), len(output_hashes)))
    modules = {"v5": (synthetic_v5, args.v5_count,
                      args.v5_dataset_seed),
               "v6": (synthetic_v6, args.v6_count,
                      args.v6_dataset_seed)}
    generated, stats_by, seed_by = {}, {}, {}
    for version, (module, count, seed_arg) in modules.items():
        exclude_p = exclude_c = None
        if version == "v6" and generated.get("v5"):
            exclude_p = {r["prompt_sha256"]
                         for r in generated["v5"]
                         if r.get("prompt_sha256")}
            exclude_c = {r["code_sha256"] for r in generated["v5"]
                         if r.get("code_sha256")}
        records, stats, seed = _generate_version(
            module, count, seed_arg, prompt_hashes, output_hashes,
            exclude_prompt_hashes=exclude_p,
            exclude_code_hashes=exclude_c)
        generated[version] = records
        stats_by[version] = stats
        seed_by[version] = seed
        print("Dataset %s: %d générés (graine %d)"
              % (version, len(records), seed), flush=True)

    v6_kept, cross_dedup = drop_cross_version_prompt_duplicates(
        generated["v5"], generated["v6"])
    kept_by = {"v5": generated["v5"], "v6": v6_kept}

    # Splits group-aware PAR VERSION, puis combinaison mélangée.
    splits = {}
    for version, (module, _count, _seed) in modules.items():
        if kept_by[version]:
            splits[version] = module.group_aware_split(
                kept_by[version], val_fraction=args.val_fraction,
                seed=args.seed)
        else:
            splits[version] = ([], [])
    train_records, val_records = combine_splits(
        splits["v5"][0], splits["v5"][1],
        splits["v6"][0], splits["v6"][1], seed=args.seed)
    assert_groups_intact(train_records, val_records)
    combined = train_records + val_records
    overlap = overlap_counts(combined, prompt_hashes, output_hashes)
    if overlap["prompt_overlap"] or \
            overlap["expected_output_overlap"]:
        raise ValueError("recouvrement éval non nul : %s" % overlap)

    dataset_phase = {
        "eval_tasks": n_eval,
        "eval_filter_source": eval_filter_source,
        "eval_overlap_combined": overlap,
        "cross_dedup": cross_dedup,
        "combined": {
            "train_records": len(train_records),
            "val_records": len(val_records),
            "train_by_version_category": counts_by(
                train_records, "dataset_version", "category"),
            "val_by_version_category": counts_by(
                val_records, "dataset_version", "category"),
            "split": "group-aware per version, then deterministic "
                     "group-atomic combined shuffle",
            "shuffle_seed": args.seed,
        },
        "seconds": round(time.time() - t0, 2),
    }
    for version, (module, count, _seed) in modules.items():
        path = os.path.join(args.out, "train_v7_%s.jsonl" % version)
        file_sha = _write_jsonl(kept_by[version], path)
        dataset_phase[version] = {
            "requested": count,
            "generated": len(generated[version]),
            "after_cross_dedup": len(kept_by[version]),
            "train_records": len(splits[version][0]),
            "val_records": len(splits[version][1]),
            "seed": seed_by[version],
            "stats": stats_by[version],
            "file": path,
            "file_sha256": file_sha,
        }
        if count:
            manifest = _build_manifest(
                module, stats_by[version], seed_by[version], file_sha,
                {"eval_tasks": n_eval,
                 "prompt_overlap": overlap["prompt_overlap"],
                 "expected_output_overlap":
                     overlap["expected_output_overlap"]},
                extra={"train_records": len(splits[version][0]),
                       "val_records": len(splits[version][1]),
                       "after_cross_version_dedup":
                           len(kept_by[version]),
                       "split": "group-aware (contrast groups intact)"})
            _write_json(manifest, os.path.join(
                args.out, "train_v7_%s_manifest.json" % version))
    train_path = os.path.join(args.out, "combined_train.jsonl")
    val_path = os.path.join(args.out, "combined_val.jsonl")
    dataset_phase["combined"]["train_file_sha256"] = _write_jsonl(
        train_records, train_path)
    dataset_phase["combined"]["val_file_sha256"] = _write_jsonl(
        val_records, val_path)
    _write_json({"dataset": "combined v6+v5-replay",
                 "training_only": True, **dataset_phase},
                os.path.join(
                    args.out,
                    "train_v7_v5v6_combined_manifest.json"))
    report["phases"]["dataset"] = dataset_phase
    print("Combiné: train %d / val %d, overlap éval %s, dédup "
          "croisée -%d, %.1fs"
          % (len(train_records), len(val_records), overlap,
             cross_dedup["dropped_records"], time.time() - t0),
          flush=True)

    # 2. Comptabilité jetons exacte + plan (avant entraînement).
    encode_raw = lambda text: bpe.encode(  # noqa: E731
        text, add_bos=False, add_eos=False)
    seq_len_choice = None
    if args.seq_len == 0:
        lengths = record_token_lengths(
            train_records + val_records, encode_raw)
        seq_len_choice = choose_seq_len(
            lengths,
            max_skipped_fraction=args.max_skipped_fraction)
        args.seq_len = seq_len_choice["seq_len"]
        config["seq_len_resolved"] = args.seq_len
        print("seq_len auto mesuré : %s" % seq_len_choice,
              flush=True)
    train_tokens = token_accounting(train_records, encode_raw,
                                    args.seq_len)
    val_tokens = token_accounting(val_records, encode_raw, args.seq_len)
    plan = plan_training(
        train_tokens["kept"], args.batch_size, args.grad_accum,
        args.epochs, args.seq_len,
        train_tokens["supervised_tokens_kept"],
        steps_override=args.steps)
    report["phases"]["accounting"] = {
        "train_tokens": train_tokens, "val_tokens": val_tokens,
        "seq_len_choice": seq_len_choice,
        "plan": plan, "actual": {}}
    records_label = (
        "%d" % plan["records_seen"] if plan["records_seen_exact"]
        else "%d-%d (borne, lot partiel bucketing)"
        % (plan["records_seen_min"], plan["records_seen_max"]))
    print("Plan: %d micro-lots, %d pas optimiseur, %s records vus "
          "(%.3f époques max), ~%d jetons supervisés vus ; écartés "
          "seq_len train %d / val %d (max requis %d)"
          % (plan["micro_steps"], plan["optimizer_steps"],
             records_label, plan["epochs_seen"],
             plan["supervised_tokens_seen_expected"],
             train_tokens["skipped_too_long"],
             val_tokens["skipped_too_long"],
             max(train_tokens["max_seq_len_needed"],
                 val_tokens["max_seq_len_needed"])), flush=True)
    total_records = train_tokens["records"] + val_tokens["records"]
    total_skipped = (train_tokens["skipped_too_long"]
                     + val_tokens["skipped_too_long"])
    if not args.skip_train and total_records and \
            total_skipped / total_records > args.max_skipped_fraction:
        raise ValueError(
            "%d/%d enregistrements dépassent seq_len=%d (max requis "
            "%d) : augmenter --seq-len ou --max-skipped-fraction"
            % (total_skipped, total_records, args.seq_len,
               max(train_tokens["max_seq_len_needed"],
                   val_tokens["max_seq_len_needed"])))

    # 3. Entraînement completion-only batché.
    cfg = replace(MICRO, name="shion-micro-rope-bpe", use_rope=True)
    if not args.skip_train:
        t0 = time.time()
        history: list = []
        summary = train(
            cfg, None, args.out, steps=plan["micro_steps"],
            seq_len=args.seq_len, grad_accum_steps=args.grad_accum,
            batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            log_every=args.log_every,
            save_every=args.save_every or None,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
            max_grad_norm=args.max_grad_norm, val_fraction=0.0,
            val_every=args.val_every, val_batches=args.val_batches,
            resume_from=resume, resume_mode=resume_mode,
            tokenizer_kind="bpe",
            merges_path=args.merges, dataset_jsonl=train_path,
            val_dataset_jsonl=val_path, completion_only=True,
            completion_length_bucket=True,
            completion_epoch_sampling=True, history=history)
        seconds = time.time() - t0
        report["phases"]["accounting"]["actual"] = actual_accounting(
            summary, plan)
        report["phases"]["train"] = {
            "summary": summary, "history": history,
            "resume_from": resume, "resume_mode": resume_mode,
            "fresh": resume is None,
            "lr_schedule": "linear warmup (%d optimizer steps) then "
                           "cosine to %g x peak %g"
                           % (args.warmup_steps, args.min_lr_ratio,
                              args.lr),
            "seconds": round(seconds, 2),
            "positions_per_second": round(
                float(summary.get("jetons_vus", 0)) / seconds, 1)
            if seconds else None}
        print("Train: %.1fs, résumé %s" % (seconds, summary),
              flush=True)

    if not os.path.isfile(os.path.join(args.out, "meta.json")):
        raise ValueError("aucun checkpoint dans --out (%s) : entraîner "
                         "d'abord ou corriger --out" % args.out)
    meta = load_meta(args.out)
    eff_cfg = config_from_meta(meta)
    report["phases"].setdefault("train", {})["params"] = \
        eff_cfg.param_count()
    report["phases"]["train"]["meta"] = meta
    engine = ShionEngine(args.out, eff_cfg, max_resident_layers=8)
    backend = engine_backend(engine)

    # 4. Sweep décodage : validation synthétique held-out uniquement.
    sweep_examples = select_sweep_examples(val_records,
                                           args.sweep_examples)
    grid = default_grid(max_new_tokens=args.max_new_tokens)
    t0 = time.time()
    sweep = sweep_decoding(backend, sweep_examples, grid,
                           dataset_kind="synthetic_validation")
    chosen = sweep.best.settings
    report["phases"]["decoding_sweep"] = {
        "examples": len(sweep_examples),
        "dataset_kind": "synthetic_validation",
        "strata": counts_by(sweep_examples, "dataset_version",
                            "category"),
        "seconds": round(time.time() - t0, 2),
        "results": [{
            "settings": vars(r.settings), "label": r.settings.label(),
            "faithful": r.faithful_count, "parse": r.parse_count,
            "nonempty": r.nonempty_count, "n": r.n,
            "mean_repetition": r.mean_repetition,
            "mean_chars": r.mean_chars} for r in sweep.results],
        "chosen": vars(chosen), "chosen_label": chosen.label()}
    print("Sweep décodage (val synthétique, n=%d): choisi %s"
          % (len(sweep_examples), chosen.label()), flush=True)
    for r in sweep.results:
        print("  %-42s fidèles %d/%d parse %d/%d rép %.3f"
              % (r.settings.label(), r.faithful_count, r.n,
                 r.parse_count, r.n, r.mean_repetition), flush=True)

    # Échantillons verbatim au réglage choisi (prompts PR #8).
    samples = []
    for prompt in SAMPLE_PROMPTS:
        t0 = time.time()
        text = backend(prompt, chosen, 1234)
        samples.append({"prompt": prompt, "response": text,
                        "seconds": round(time.time() - t0, 2)})
        print("SAMPLE prompt=%r\n---\n%s\n---" % (prompt, text),
              flush=True)
    report["samples"] = samples

    # 5. Évaluation stratifiée : brut vs système, séparés.
    if not args.skip_eval:
        sys.path.insert(0, args.eval_harness_dir)
        from eval_v7.harness import read_jsonl, score_response
        # Fail-closed immédiat (revue Ylan PR #11) : un module déjà
        # en cache ou venu d'ailleurs contourne l'insertion sys.path
        # ci-dessus ; on refuse avant tout scoring plutôt que de
        # produire un rapport étiqueté du mauvais checkout.
        verified_harness_identity = assert_harness_matches_declared(
            args.eval_harness_dir)

        tasks = read_jsonl(args.eval_tasks)
        subset = stratified_eval_subset(tasks, args.eval_per_category)
        answers = {a["id"]: a for a in read_jsonl(args.eval_answers)}
        raw_results, system_results, details = [], [], []
        t0 = time.time()
        for task in subset:
            repair = repair_generate(
                backend, task["instruction"], settings=chosen,
                seed=1234)
            raw = score_response(task, repair.raw_response,
                                 answers.get(task["id"]))
            system = score_response(task, repair.system_response,
                                    answers.get(task["id"]))
            raw_results.append((task, raw))
            system_results.append((task, system))
            details.append({
                "id": task["id"], "category": task["category"],
                "repair_attempted": repair.repair_attempted,
                "diagnostic": repair.diagnostic,
                "raw": {k: raw.get(k) for k in _EVAL_KEYS},
                "system": {k: system.get(k) for k in _EVAL_KEYS},
                "raw_failure_bucket": classify_failure(raw),
                "system_failure_bucket": classify_failure(system),
                "raw_response": repair.raw_response,
                "system_response": repair.system_response})
            print("EVAL %s %s brut vm_faithful=%s parse=%s run=%s | "
                  "système vm_faithful=%s parse=%s réparation=%s"
                  % (task["id"], task["category"],
                     raw.get("vm_faithful"), raw.get("parse"),
                     raw.get("run"), system.get("vm_faithful"),
                     system.get("parse"), repair.repair_attempted),
                  flush=True)
        eval_report = {
            "subset_n": len(subset),
            "per_category": args.eval_per_category,
            "settings": vars(chosen), "settings_label": chosen.label(),
            "seconds": round(time.time() - t0, 2),
            "raw": summarize_eval(raw_results),
            "system_repair": summarize_eval(system_results),
            "repair_attempts": sum(d["repair_attempted"]
                                   for d in details),
            "taxonomy": failure_taxonomy(details),
            "details": details}
        # Étiquette = code réellement chargé, pas seulement le jeu
        # figé (revue Ylan PR #11) ; bench_commit historique conservé
        # comme commit des tâches/empreintes figées.
        eval_report["bench_commit"] = BENCH_COMMIT
        # Identité vérifiée juste après import, réutilisée telle
        # quelle : c'est elle qui a autorisé le scoring ci-dessus.
        eval_report["harness_identity"] = verified_harness_identity
        structural_keys = sorted({
            key for _task, result in raw_results + system_results
            for key in result if "structural" in key})
        eval_report["structural_indicator"] = {
            "present_in_loaded_harness": bool(structural_keys),
            "present_in_frozen_harness": bool(structural_keys),
            "keys": structural_keys,
            "note": ("the loaded harness exposes no structural "
                     "indicator; none is invented here"
                     if not structural_keys else
                     "structural keys exposed by the loaded "
                     "harness (see harness_identity)"),
        }
        eval_report["v5_comparison"] = compare_to_v5(eval_report)
        report["eval"] = eval_report
        print("ÉVAL brut: %s" % eval_report["raw"], flush=True)
        print("ÉVAL système: %s" % eval_report["system_repair"],
              flush=True)
        print("Taxonomie: %s" % eval_report["taxonomy"], flush=True)

    report["total_seconds"] = round(time.time() - t_all, 2)
    report_path = os.path.join(args.out, "v6_report.json")
    _write_json(report, report_path)
    summary_path = os.path.join(args.out, "v6_summary.md")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(render_markdown(report))
    print("Rapport: %s\nRésumé: %s (total %.1fs)"
          % (report_path, summary_path, time.time() - t_all))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
