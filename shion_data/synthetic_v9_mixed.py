"""Pool mixte v9 : moitié v5 copie exacte + moitié v8 diversité.

Voir MIXED_V9_DESIGN.md. Les deux générateurs existants font la
vérification par exécution (tree-walker + VM) et le filtrage par
empreintes éval ; ce module compose les deux moitiés, prouve
l'absence de doublons internes et de collisions avec le dev de
garde, et fournit un split train/val par groupe entier, exact et
équilibré par source. Corpus historique jamais lu, éval jamais
entraînée, dev jamais entraîné.
"""
from __future__ import annotations

import random

GENERATOR_VERSION = "v9-mixed"
V5_SEED = 20261227   # graine fraîche : exemples v5 nouveaux
V8_SEED = 20261225   # même graine que le lot v8 diversité
SPLIT_SEED = 20261229
DEFAULT_V5_COUNT = 1200
DEFAULT_IMPOSED_COUNT = 300
DEFAULT_V8_COUNT = 1500
IMPOSED_SEED = 20261230


def _normalize(records, source):
    normalized = []
    for index, record in enumerate(records, start=1):
        row = dict(record)
        row["source_pool"] = source
        row["original_id"] = record["id"]
        row["id"] = "v9mix-%s-%05d" % (source, index)
        if not row.get("contrast_group"):
            # Singleton : groupe unique, jamais fusionné avec les
            # autres singletons lors du split par groupe.
            row["contrast_group"] = "v9mix-singleton-%s" % row["id"]
        normalized.append(row)
    return normalized


# --- Paires contrastives nom imposé DEF/CALL ---------------------
# Cible directe du défaut 0171/0175 : fonction définie et appelée
# 2/2 mais sous un nom différent du nom imposé (0/2). Chaque paire
# ne diffère QUE par le nom imposé : même gabarit, mêmes paramètres,
# même corps ; copier le nom de la consigne dans DEF et CALL est la
# seule façon de réussir les deux variantes. Vocabulaire de noms
# distinct du dev (Evaluer/Classer/Noter/Juger + Stock/Niveau/
# Panier/Score) et de v5.
_IMPOSED_VERBS = ["Baliser", "Chiffrer", "Jauger", "Marquer",
                  "Peser", "Ranger", "Signaler", "Trier",
                  "Veiller", "Zoner"]
_IMPOSED_NOUNS = ["Atelier", "Bassin", "Canal", "Digue",
                  "Escalier", "Falaise", "Grenier", "Halle",
                  "Jetee", "Lagune"]
_IMPOSED_INTROS = ["Voici :", "Voilà :", "Voici le programme :",
                   "Code complet :"]


def _imposed_pair(rng):
    """Une paire (prompt, code, expected, shape, name) x2."""
    names = []
    while len(names) < 2:
        name = rng.choice(_IMPOSED_VERBS) + rng.choice(
            _IMPOSED_NOUNS)
        if name not in names:
            names.append(name)
    shape = rng.choice(
        ["affine_one_call", "affine_two_calls",
         "threshold_if", "two_args"])
    k, c = rng.randint(2, 15), rng.randint(1, 90)
    pair = []
    if shape == "affine_one_call":
        arg = rng.randint(2, 99)
        template = rng.choice([
            "DEF {fn}(n) = n*{k}+{c}. Affiche « {fn}({arg})=<r> ».",
            "Fonction imposée `{fn}` : n*{k}+{c}, appelle-la "
            "avec {arg}, affiche « {fn}({arg})=<r> ».",
            "Le nom imposé est {fn} : définis-la (n*{k}+{c}), "
            "appelle {fn}({arg}), affiche « {fn}({arg})=<r> »."])
        for fn in names:
            code = ("@UVI\n@SYNTAX INDENT\n"
                    "DEF %s(n) ->\n    _retour = n * %d + %d\n"
                    "CALL %s(%d) -> r\n! \"%s(%d)={r}\"\n"
                    % (fn, k, c, fn, arg, fn, arg))
            pair.append((template.format(fn=fn, k=k, c=c, arg=arg),
                         code, ["%s(%d)=%d" % (fn, arg, arg * k + c)],
                         shape, fn))
    elif shape == "affine_two_calls":
        args = rng.sample(range(2, 99), 2)
        template = rng.choice([
            "DEF {fn}(n) = n*{k}+{c}. Appels imposés : {a} puis "
            "{b}, « {fn}(<x>)=<r> » par appel.",
            "Nom imposé `{fn}` (n*{k}+{c}) ; appelle-la avec {a}, "
            "puis {b}, une ligne « {fn}(<x>)=<r> » par appel."])
        for fn in names:
            lines = ["DEF %s(n) ->" % fn,
                     "    _retour = n * %d + %d" % (k, c)]
            expected = []
            for idx, arg in enumerate(args, start=1):
                lines.append("CALL %s(%d) -> r%d" % (fn, arg, idx))
                lines.append("! \"%s(%d)={r%d}\"" % (fn, arg, idx))
                expected.append("%s(%d)=%d" % (fn, arg, arg * k + c))
            code = "@UVI\n@SYNTAX INDENT\n" + "\n".join(lines) + "\n"
            pair.append((template.format(fn=fn, k=k, c=c,
                                         a=args[0], b=args[1]),
                         code, expected, shape, fn))
    elif shape == "threshold_if":
        seuil = rng.randint(5, 40)
        arg = seuil + rng.choice([-1, 1]) * rng.randint(1, 15)
        template = rng.choice([
            "Définis `DEF {fn}(n)` : n*{k} si n atteint {seuil}, "
            "sinon n+{k} (condition dans la fonction). Appelle "
            "{fn}({arg}) et affiche le résultat.",
            "Nom imposé {fn} : renvoie n*{k} quand n >= {seuil}, "
            "sinon n+{k}. Affiche {fn}({arg})."])
        for fn in names:
            code = ("@UVI\n@SYNTAX INDENT\n"
                    "DEF %s(n) ->\n    ~ n >= %d ->\n"
                    "        _retour = n * %d\n    || ->\n"
                    "        _retour = n + %d\n"
                    "CALL %s(%d) -> resultat\n! resultat\n"
                    % (fn, seuil, k, k, fn, arg))
            expected = [str(arg * k if arg >= seuil else arg + k)]
            pair.append((template.format(fn=fn, k=k, seuil=seuil,
                                         arg=arg),
                         code, expected, shape, fn))
    else:  # two_args
        x, y = rng.sample(range(3, 90), 2)
        template = rng.choice([
            "DEF {fn}(a, b) = a*{k}-b+{c}. Appels : ({x}, {y}) "
            "puis ({y}, {x}), « {fn}(<a>, <b>)=<r> » par appel.",
            "Nom imposé `{fn}` : a puis b, renvoie a*{k}-b+{c}. "
            "{fn}({x}, {y}) puis {fn}({y}, {x})."])
        for fn in names:
            code = ("@UVI\n@SYNTAX INDENT\n"
                    "DEF %s(a, b) ->\n"
                    "    _retour = a * %d - b + %d\n"
                    "CALL %s(%d, %d) -> r1\n"
                    "! \"%s(%d, %d)={r1}\"\n"
                    "CALL %s(%d, %d) -> r2\n"
                    "! \"%s(%d, %d)={r2}\"\n"
                    % (fn, k, c, fn, x, y, fn, x, y,
                       fn, y, x, fn, y, x))
            expected = ["%s(%d, %d)=%d" % (fn, x, y, x * k - y + c),
                        "%s(%d, %d)=%d" % (fn, y, x, y * k - x + c)]
            pair.append((template.format(fn=fn, k=k, c=c, x=x, y=y),
                         code, expected, shape, fn))
    return pair


def generate_imposed_name_pairs(
        count=DEFAULT_IMPOSED_COUNT, seed=IMPOSED_SEED,
        eval_prompt_hashes=frozenset(),
        eval_output_hashes=frozenset(),
        exclude_prompt_hashes=frozenset(),
        exclude_code_hashes=frozenset()):
    """``count`` exemples en paires ne différant que par le nom.

    Vérifiés par exécution ; le nom imposé doit apparaître dans la
    consigne et être exactement le nom défini ET appelé (AST).
    """
    from shion_data.synthetic import (
        SYSTEM_PROMPT, code_digest, output_digest, prompt_digest,
        verify_code)
    from shion_data.synthetic_v8_diversity import ast_constructs

    if count <= 0 or count % 2:
        raise ValueError("count imposé doit être pair et positif")
    rng = random.Random(seed)
    records, seen_prompts, seen_codes = [], set(), set()
    stats = {"attempts": 0, "accepted": 0, "pairs": 0,
             "rejected": 0, "by_shape": {}}
    cap = count * 80 + 200
    while len(records) < count:
        stats["attempts"] += 1
        if stats["attempts"] > cap:
            raise RuntimeError(
                "génération noms imposés épuisée : %d/%d en %d "
                "tentatives" % (len(records), count, cap))
        pair = _imposed_pair(rng)
        hashes = [(prompt_digest(p), code_digest(code),
                   output_digest(exp))
                  for p, code, exp, _shape, _fn in pair]
        if any(p in seen_prompts or p in exclude_prompt_hashes
               or p in eval_prompt_hashes
               or c in seen_codes or c in exclude_code_hashes
               or o in eval_output_hashes
               for p, c, o in hashes):
            stats["rejected"] += 1
            continue
        ok = True
        for (prompt, code, expected, _shape, fn) in pair:
            check = verify_code(code, expected)
            constructs = ast_constructs(code)
            if not (check["parse"] and check["run"]
                    and check["vm_agree"]
                    and check["output_match"]
                    and fn in prompt
                    and constructs["function_defs"] == [fn]
                    and constructs["function_calls"] == [fn]):
                ok = False
                break
        if not ok:
            stats["rejected"] += 1
            continue
        group = "v9imposed-pair-%04d" % stats["pairs"]
        stats["pairs"] += 1
        for variant, ((prompt, code, expected, shape, fn),
                      (p_hash, c_hash, o_hash)) in enumerate(
                          zip(pair, hashes)):
            seen_prompts.add(p_hash)
            seen_codes.add(c_hash)
            # Même intro dans la paire : seul le nom diffère.
            intro = _IMPOSED_INTROS[
                stats["pairs"] % len(_IMPOSED_INTROS)]
            records.append({
                "id": "v9name-%s-%04d" % (shape, len(records)),
                "category": "imposed_name_def_call",
                "subcategory": shape,
                "generator_version": GENERATOR_VERSION,
                "generator_family": "train-v9/imposed_name/%s"
                                    % shape,
                "contrast_group": group,
                "variant": variant,
                "imposed_function_name": fn,
                "prompt_sha256": p_hash,
                "code_sha256": c_hash,
                "expected_output": expected,
                "expected_output_sha256": o_hash,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant",
                     "content": intro + "\n\n```uvi\n"
                     + code.rstrip("\n") + "\n```"}]})
            stats["by_shape"][shape] = \
                stats["by_shape"].get(shape, 0) + 1
            stats["accepted"] += 1
    return records, stats


def build_mixed_pool(v5_count=DEFAULT_V5_COUNT,
                     imposed_count=DEFAULT_IMPOSED_COUNT,
                     v8_count=DEFAULT_V8_COUNT,
                     eval_prompt_hashes=frozenset(),
                     eval_output_hashes=frozenset(),
                     guard_records=(),
                     v5_seed=V5_SEED, v8_seed=V8_SEED,
                     imposed_seed=IMPOSED_SEED):
    """Construit le pool mixte vérifié, ou lève.

    ``guard_records`` : dev 60 mesuré + dev 120 de garde. Aucune
    collision d'ID/consigne/code/groupe avec la garde, aucune
    empreinte consigne/trace du filtre éval épinglé, aucun doublon
    interne entre les deux moitiés.
    """
    from shion_data.synthetic_v5 import generate_dataset as gen_v5
    from shion_data.synthetic_v5 import scaled_quotas
    from shion_data.synthetic_v8_diversity import (
        generate_dataset as gen_v8, separation_report)

    if v5_count <= 0 or v8_count <= 0 or imposed_count <= 0:
        raise ValueError("toutes les parts du pool doivent être "
                         "strictement positives")
    guard = list(guard_records)
    guard_prompts = {r["prompt_sha256"] for r in guard}
    guard_codes = {r["code_sha256"] for r in guard}
    guard_groups = {r["contrast_group"] for r in guard}

    v8_records, v8_stats = gen_v8(
        v8_count, seed=v8_seed,
        eval_prompt_hashes=eval_prompt_hashes,
        eval_output_hashes=eval_output_hashes,
        exclude_prompt_hashes=guard_prompts,
        exclude_code_hashes=guard_codes,
        exclude_groups=guard_groups)
    imposed_records, imposed_stats = generate_imposed_name_pairs(
        imposed_count, seed=imposed_seed,
        eval_prompt_hashes=eval_prompt_hashes,
        eval_output_hashes=eval_output_hashes,
        exclude_prompt_hashes=guard_prompts | {
            r["prompt_sha256"] for r in v8_records},
        exclude_code_hashes=guard_codes | {
            r["code_sha256"] for r in v8_records})
    others = v8_records + imposed_records
    v5_records, v5_stats = gen_v5(
        seed=v5_seed, quotas=scaled_quotas(v5_count),
        eval_prompt_hashes=eval_prompt_hashes,
        eval_output_hashes=eval_output_hashes,
        exclude_prompt_hashes=guard_prompts | {
            r["prompt_sha256"] for r in others},
        exclude_code_hashes=guard_codes | {
            r["code_sha256"] for r in others})

    if len(v5_records) != v5_count or len(v8_records) != v8_count \
            or len(imposed_records) != imposed_count:
        raise ValueError(
            "pool mixte incomplet : v5 %d/%d, imposé %d/%d, "
            "v8 %d/%d"
            % (len(v5_records), v5_count,
               len(imposed_records), imposed_count,
               len(v8_records), v8_count))
    records = (_normalize(v5_records, "v5")
               + _normalize(imposed_records, "imposed_name")
               + _normalize(v8_records, "v8"))

    for key in ("id", "prompt_sha256", "code_sha256"):
        values = [r[key] for r in records]
        if len(set(values)) != len(values):
            raise ValueError(
                "doublons internes dans le pool mixte : %s" % key)
    eval_prompt_collisions = len(
        {r["prompt_sha256"] for r in records}
        & set(eval_prompt_hashes))
    eval_output_collisions = len(
        {r["expected_output_sha256"] for r in records}
        & set(eval_output_hashes))
    if eval_prompt_collisions or eval_output_collisions:
        raise ValueError(
            "empreintes éval dans le pool mixte : consigne %d, "
            "trace %d" % (eval_prompt_collisions,
                          eval_output_collisions))
    stats = {
        "generator_version": GENERATOR_VERSION,
        "v5_count": v5_count, "imposed_count": imposed_count,
        "v8_count": v8_count,
        "v5_seed": v5_seed, "imposed_seed": imposed_seed,
        "v8_seed": v8_seed,
        "imposed_stats": imposed_stats,
        "v5_quotas": scaled_quotas(v5_count),
        "v5_stats": v5_stats, "v8_stats": v8_stats,
        "eval_prompt_collisions": eval_prompt_collisions,
        "eval_output_collisions": eval_output_collisions,
        "internal_duplicates": 0,
    }
    if guard:
        # Séparation contre la garde entière (dev 60 + dev 120
        # dédupliqués par l'appelant si besoin) ; l'appelant
        # rapporte aussi dev 60 et dev 120 séparément.
        stats["separation_guard"] = separation_report(
            records, guard)
        for key in ("id_collisions", "prompt_collisions",
                    "code_collisions", "group_collisions"):
            if stats["separation_guard"][key]:
                raise ValueError(
                    "séparation pool/garde rompue : %s=%d"
                    % (key, stats["separation_guard"][key]))
    return records, stats


def exact_group_split(records, val_count, seed=SPLIT_SEED):
    """Split train/val par groupe entier, val de taille exacte.

    Les groupes sont mélangés déterministiquement puis ajoutés à
    val seulement s'ils tiennent dans le reliquat ; refus explicite
    si la taille exacte est inatteignable sans couper un groupe.
    """
    groups = {}
    for record in records:
        groups.setdefault(record["contrast_group"], []).append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val, train_records, remaining = [], [], val_count
    for key in keys:
        if 0 < remaining and len(groups[key]) <= remaining:
            val.extend(groups[key])
            remaining -= len(groups[key])
        else:
            train_records.extend(groups[key])
    if remaining != 0 or not train_records:
        raise ValueError(
            "split par groupe exact impossible : reliquat val %d "
            "pour cible %d" % (remaining, val_count))
    shared = ({r["contrast_group"] for r in val}
              & {r["contrast_group"] for r in train_records})
    if shared:
        raise ValueError("groupes partagés train/val : %s" % shared)
    return train_records, val


def balanced_split(records, val_fraction=0.1, seed=SPLIT_SEED):
    """Split exact par source : train/val équilibrés v5/v8."""
    train_records, val = [], []
    per_source = {}
    for source in ("v5", "imposed_name", "v8"):
        rows = [r for r in records if r["source_pool"] == source]
        if not rows:
            raise ValueError("source absente du pool : %s" % source)
        val_count = int(round(len(rows) * val_fraction))
        source_train, source_val = exact_group_split(
            rows, val_count, seed=seed + ("v5", "imposed_name", "v8").index(source))
        per_source[source] = {"train": len(source_train),
                              "val": len(source_val)}
        train_records.extend(source_train)
        val.extend(source_val)
    rng = random.Random(seed)
    rng.shuffle(train_records)
    rng.shuffle(val)
    return train_records, val, per_source
