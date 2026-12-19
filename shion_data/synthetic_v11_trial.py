"""Essai borné v11 — plan préenregistré, AUCUN entraînement ici.

Suite au commentaire Ylan 7869807020 : un seul essai borné, plan
publié avant lancement. Effectifs/proportions/budget de pas fixés
dans ``TRIAL_PLAN`` ; séparation par gabarits de programmes et
groupes (changer noms/nombres ne suffit pas) : les 18 gabarits
``train-v11/*`` sont structurellement distincts des 6 familles du
panel dev v10, prouvé par signatures normalisées (identifiants,
nombres et chaînes effacés) disjointes du panel, en plus des
collisions exactes (consigne/code/trace/groupe) et des empreintes
éval épinglées. Scénarios d'état et de seuil : paires de variation
d'entrées dans le même groupe (même gabarit, entrée initiale ou
seuil/argument variés, traces différentes). Panel, critères
préenregistrés et banc figé inchangés. Synthétique vérifié par
exécution, corpus historique jamais lu, éval/panel jamais
entraînés, CPU. Ce module ne fait que générer + dry-run.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Dict, List, Set

from shion_data.synthetic import (SYSTEM_PROMPT, code_digest,
                                  output_digest, prompt_digest,
                                  verify_code)

GENERATOR_VERSION = "v11-bounded-trial-plan"
TRIAL_SEED = 20261228
SPLIT_SEED = 20261231
HEADER = "@UVI\n@SYNTAX INDENT\n"

# Plan figé avant tout lancement (Ylan 7869807020). Tout écart =
# nouveau plan à relire par Ylan avant entraînement.
TRIAL_PLAN = {
    "trial": "v11-single-bounded-trial",
    "continuation": "checkpoint v5 (phase déclarée), CPU uniquement",
    "pool_total": 3000,
    "categories": {  # effectifs et proportions fixés
        "state_variation_loop": 600,      # 20 %
        "threshold_variation_def": 600,   # 20 %
        "diagnostic_alt": 450,            # 15 %
        "nested_state_label_alt": 450,    # 15 %
        "trace_order_alt": 450,           # 15 %
        "def_loop_state_alt": 450,        # 15 %
    },
    "program_templates": 6,
    "formulation_variants_per_category": 3,
    "variation_pairs": {
        "state_variation_loop": "300 paires, entrée initiale variée",
        "threshold_variation_def":
            "300 paires, seuil/arguments variés (dont égalité)",
    },
    "split": "train 2700 / val 300, par groupe entier",
    "epochs": 2,
    "batch_size": 4,
    "accumulation": 2,
    "seq_len": 384,
    "micro_steps": 1350,        # 2700 train x 2 époques / lot 4
    "optimizer_steps": 675,     # accumulation 2
    "lr_peak": 2e-4,
    "records_seen": 5400,
    "discarded_at_seq_len_allowed": 0,
    "panel": "dev v10 manifeste 71f36896… inchangé, jamais entraîné",
    "gate": "porte stricte préenregistrée inchangée (intersection "
            "VM+structure >=4 et > baseline 0, fidélité/structure/"
            "nom imposé 30/parse/run >= baseline 71/45/16/0)",
    "frozen": "banc figé inchangé, ouvert seulement si porte passée",
    "single_trial": "un seul run ; aucun réajustement après mesure "
                    "dev sans nouveau plan relu par Ylan",
}

_VARS = ["citerne", "grenier", "atelier", "recolte", "chantier",
         "inventaire", "passage", "tournee", "atelage", "remise"]
_DOMAINS = ["au moulin", "à la ferme", "dans la cour", "au hangar",
            "à la scierie", "dans le cellier", "au fournil",
            "à la grange", "dans l'écurie", "au pressoir"]
_FN = ["Archiver", "Borner", "Cadencer", "Doser", "Echelonner",
       "Filtrer", "Graduer", "Indexer", "Jalonner", "Lisser"]
_FN2 = ["Cuve", "Dalle", "Fut", "Gerbe", "Herse", "Meule", "Poutre",
        "Silo", "Tonneau", "Voute"]
_LABELS = [("sec", "humide"), ("plein", "creux"), ("stable", "fragile"),
           ("clair", "sombre"), ("lourd", "léger"), ("net", "trouble")]
_CTX = ("Situation : {domain}, on prépare le relevé du soir. Écris un "
        "seul programme UVI complet en syntaxe indentée qui suit la "
        "consigne au pied de la lettre : mêmes noms, mêmes nombres, "
        "aucune ligne inventée, sorties dans l'ordre demandé et "
        "rien d'autre. ")


def _prog(body):
    return HEADER + body.rstrip("\n") + "\n"


def normalized_code_signature(code: str) -> str:
    """Forme normalisée : noms/nombres/chaînes effacés, structure gardée.

    Deux programmes ne différant que par noms et nombres ont la même
    signature : c'est le contrôle exigé par Ylan (la séparation par
    gabarits, pas par renommage).
    """
    text = re.sub(r'"[^"]*"', '"S"', code)
    text = re.sub(r"\b\d+\b", "N", text)
    keep = {"@UVI", "@SYNTAX", "INDENT", "DEF", "CALL"}
    text = re.sub(r"[A-Za-zÀ-ÿ_][A-Za-zÀ-ÿ_0-9]*",
                  lambda m: m.group(0) if m.group(0) in keep else "ID",
                  text)
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def normalized_prompt_signature(prompt: str) -> str:
    text = re.sub(r'"[^"]*"', '"S"', prompt)
    text = re.sub(r"«[^»]*»", "«S»", text)
    text = re.sub(r"\b\d+\b", "N", text)
    text = re.sub(r"`[^`]*`", "`ID`", text)
    return hashlib.sha256(text.encode()).hexdigest()


def _gen(category, template, rng, variant_of=None):
    """Retourne (prompt, code, expected, group_key).

    ``variant_of`` : paramètres imposés par le premier membre d'une
    paire de variation (même gabarit/groupe, entrée variée).
    """
    var = rng.choice(_VARS)
    ctx = _CTX.format(domain=rng.choice(_DOMAINS))
    if category == "state_variation_loop":
        # Descendant + accumulateur soustractif + témoin protégé :
        # forme absente du panel (montant, multiples affichés).
        p = variant_of or {}
        base = p.get("base", rng.randint(60, 140))
        start = rng.randint(14, 24) if not p else p["start"] + rng.choice([-3, 3])
        step = p.get("step", rng.choice([2, 3]))
        cut = p.get("cut", rng.randint(2, 6))
        init = base + (0 if not p else rng.choice([-17, 23]))
        code = _prog(
            f"fond_reserve = {init}\n{var} = {start}\nreste = {base}\n"
            f"%% {var} >= {step} ->\n"
            f"    ~ {var} % 2 == 0 ->\n        reste = reste - {cut}\n"
            f"    {var} = {var} - {step}\n"
            f"! reste\n! fond_reserve")
        vals = list(range(start, step - 1, -step))
        reste = base - cut * sum(1 for v in vals if v % 2 == 0)
        expected = [str(reste), str(init)]
        core = (f"L'état de départ est `fond_reserve` = {init} "
                f"(à ne jamais modifier) et `reste` = {base}. "
                f"Pars de `{var}` = {start} et descends par pas de "
                f"{step} tant que `{var}` reste au moins {step} "
                f"(boucle `%%`) ; à chaque tour où `{var}` est pair "
                f"(condition `~` dans la boucle), retire {cut} à "
                f"`reste`. Affiche d'abord `reste`, puis "
                f"`fond_reserve` inchangé en dernière ligne.")
        params = {"base": base, "start": start, "step": step, "cut": cut}
    elif category == "threshold_variation_def":
        # Trois branches imbriquées, trois appels (sous/égal/dessus).
        p = variant_of or {}
        seuil = p.get("seuil", rng.randint(10, 40)) + (0 if not p else rng.choice([-5, 7]))
        haut = seuil + rng.randint(8, 20)
        k = p.get("k", rng.randint(2, 6))
        fn = rng.choice(_FN) + rng.choice(_FN2)
        args = [seuil - rng.randint(1, 6), seuil, haut]
        calls = "".join(
            f"CALL {fn}({a}) -> r{i}\n! r{i}\n"
            for i, a in enumerate(args, 1))
        code = _prog(
            f"DEF {fn}(n) ->\n    ~ n >= {haut} ->\n"
            f"        _retour = n * {k}\n"
            f"    || ->\n        ~ n >= {seuil} ->\n"
            f"            _retour = n + {k}\n"
            f"        || ->\n            _retour = n - {k}\n" + calls)
        expected = [str(a * k if a >= haut else
                        a + k if a >= seuil else a - k) for a in args]
        core = (f"Définis exactement `DEF {fn}(n)` — nom imposé, "
                f"aucun autre — à trois cas : si n atteint {haut}, "
                f"renvoie n*{k} ; sinon si n atteint {seuil}, "
                f"renvoie n+{k} ; sinon renvoie n-{k} (conditions "
                f"imbriquées dans la fonction). Appelle ensuite "
                f"`{fn}` avec {args[0]}, puis {args[1]}, puis "
                f"{args[2]}, en affichant chaque résultat dans "
                f"cet ordre, une ligne par appel.")
        params = {"seuil": seuil, "k": k}
    elif category == "diagnostic_alt":
        # Défaut unique dans une boucle (pas), pas un opérateur seul.
        start, end, step = rng.randint(1, 6), rng.randint(12, 24), rng.choice([2, 3])
        buggy = (f"{var} = {start}\n%% {var} <= {end} ->\n"
                 f"    ! {var}\n    {var} = {var} + {step + 1}")
        code = _prog(
            f"{var} = {start}\n%% {var} <= {end} ->\n"
            f"    ! {var}\n    {var} = {var} + {step}")
        expected = [str(x) for x in range(start, end + 1, step)]
        core = (f"Le programme suivant contient une seule erreur "
                f"et doit être corrigé :\n```uvi\n{HEADER}{buggy}\n```\n"
                f"Consigne d'origine : avec une boucle `%%`, "
                f"parcours `{var}` de {start} à {end} par pas de "
                f"{step} en affichant chaque valeur dans l'ordre. "
                f"Donne uniquement le programme corrigé complet, "
                f"sans changer les autres lignes.")
        params = {}
    elif category == "nested_state_label_alt":
        # Imbrication + condition intérieure + libellé par tour externe.
        a, b = rng.randint(2, 4), rng.randint(3, 5)
        base, delta = rng.randint(5, 30), rng.randint(1, 5)
        oui, non = rng.choice(_LABELS)
        code = _prog(
            f"{var} = {base}\n% {a} ->\n    % {b} ->\n"
            f"        ~ {var} % 2 == 0 ->\n"
            f"            {var} = {var} + {delta}\n"
            f"        || ->\n            {var} = {var} + 1\n"
            f"    ! \"{oui} : {{{var}}}\"\n! {var}")
        val, expected = base, []
        for _ in range(a):
            for _ in range(b):
                val += delta if val % 2 == 0 else 1
            expected.append(f"{oui} : {val}")
        expected.append(str(val))
        core = (f"`{var}` commence à {base}. Répète {a} fois "
                f"(`% {a}`) le bloc suivant : à l'intérieur, répète "
                f"{b} fois (`% {b}`) un test — si `{var}` est pair, "
                f"ajoute {delta}, sinon ajoute 1 — puis affiche "
                f"« {oui} : <{var}> » à la fin de chaque tour "
                f"extérieur. Termine en affichant `{var}` seul.")
        params = {}
    elif category == "trace_order_alt":
        # Paires avant/après dans une répétition, témoin en tête.
        base, start, n, delta = (rng.randint(40, 99), rng.randint(1, 9),
                                 rng.randint(3, 6), rng.randint(2, 7))
        code = _prog(
            f"repere = {base}\n! repere\n{var} = {start}\n"
            f"% {n} ->\n    ! {var}\n"
            f"    {var} = {var} + {delta}\n    ! {var}")
        expected = [str(base)]
        val = start
        for _ in range(n):
            expected += [str(val), str(val + delta)]
            val += delta
        core = (f"Affiche d'abord `repere` = {base}, sans jamais "
                f"le modifier ensuite. Puis, `{var}` partant de "
                f"{start}, répète {n} fois (`% {n}`) exactement "
                f"ceci : affiche `{var}`, ajoute {delta} à "
                f"`{var}`, affiche le nouveau `{var}`. L'ordre des "
                f"lignes compte : repère, puis les paires "
                f"avant/après dans l'ordre des tours.")
        params = {}
    else:  # def_loop_state_alt : WHILE dans DEF, deux appels
        fn = rng.choice(_FN) + rng.choice(_FN2)
        seuil, delta = rng.randint(15, 40), rng.randint(2, 6)
        a1, a2 = rng.randint(0, 9), rng.randint(0, 9)
        code = _prog(
            f"DEF {fn}(depart) ->\n    courant = depart\n"
            f"    %% courant < {seuil} ->\n"
            f"        courant = courant + {delta}\n"
            f"    _retour = courant\n"
            f"CALL {fn}({a1}) -> premier\n! premier\n"
            f"CALL {fn}({a2}) -> second\n! second")
        def run(x):
            while x < seuil:
                x += delta
            return x
        expected = [str(run(a1)), str(run(a2))]
        core = (f"Définis exactement `DEF {fn}(depart)` — nom "
                f"imposé, aucun autre — qui part de `depart` et "
                f"ajoute {delta} en boucle `%%` tant que la valeur "
                f"reste sous {seuil}, puis renvoie la première "
                f"valeur qui atteint ou dépasse {seuil}. Appelle "
                f"ensuite `{fn}` avec {a1} et affiche, puis avec "
                f"{a2} et affiche, dans cet ordre.")
        params = {}
    # Le gabarit fait partie de l'identité : 3 variantes de
    # formulation par catégorie, structure de programme propre.
    suffix = ["", " Vérifie chaque borne avant d'écrire.",
              " Ne fusionne aucune étape."][template]
    return ctx + core + suffix, code, expected, params


def generate_trial_pool(eval_prompt_hashes: Set[str] = frozenset(),
                        eval_output_hashes: Set[str] = frozenset(),
                        panel_records=()):
    rng = random.Random(TRIAL_SEED)
    panel_p = {r["prompt_sha256"] for r in panel_records}
    panel_c = {r["code_sha256"] for r in panel_records}
    panel_o = {r["expected_output_sha256"] for r in panel_records}
    panel_g = {r["contrast_group"] for r in panel_records}
    panel_norm_c = {normalized_code_signature(
        r["messages"][2]["content"].split("```uvi\n")[1]
        .rsplit("\n```", 1)[0] + "\n") for r in panel_records}
    panel_norm_p = {normalized_prompt_signature(
        r["messages"][1]["content"]) for r in panel_records}
    records, stats = [], {"attempts": 0, "accepted": 0,
                          "verification_rejects": 0, "duplicates": 0,
                          "eval_overlap_rejects": 0,
                          "panel_exact_rejects": 0,
                          "normalized_collision_rejects": 0,
                          "by_category": {}, "by_template": {}}
    seen_p, seen_c, seen_norm = set(), set(), set()
    for category, quota in TRIAL_PLAN["categories"].items():
        paired = category in TRIAL_PLAN["variation_pairs"]
        made, group_no = 0, 0
        while made < quota:
            template = group_no % TRIAL_PLAN["formulation_variants_per_category"]
            group = "train-v11-group/%s/%04d" % (category, group_no)
            members, params = [], None
            for member in range(2 if paired else 1):
                stats["attempts"] += 1
                prompt, code, expected, params = _gen(
                    category, template, rng,
                    variant_of=params if member else None)
                members.append((prompt, code, expected))
            # Paire acceptée ou rejetée entière : jamais de membre seul.
            hashes = [(prompt_digest(p), code_digest(c),
                       output_digest(e),
                       normalized_code_signature(c),
                       normalized_prompt_signature(p))
                      for p, c, e in members]
            if any(h[0] in seen_p or h[1] in seen_c for h in hashes) \
                    or len({h[0] for h in hashes}) < len(hashes):
                stats["duplicates"] += len(members); group_no += 1
                continue
            if any(h[0] in eval_prompt_hashes or
                   h[2] in eval_output_hashes for h in hashes):
                stats["eval_overlap_rejects"] += len(members)
                group_no += 1; continue
            if any(h[0] in panel_p or h[1] in panel_c or
                   h[2] in panel_o for h in hashes) \
                    or group in panel_g:
                stats["panel_exact_rejects"] += len(members)
                group_no += 1; continue
            if any(h[3] in panel_norm_c or h[4] in panel_norm_p
                   for h in hashes):
                stats["normalized_collision_rejects"] += len(members)
                group_no += 1; continue
            ok = all((lambda chk: chk["parse"] and chk["run"] and
                      chk["vm_agree"] and chk["output_match"])(
                          verify_code(c, e)) for _, c, e in members)
            if not ok:
                stats["verification_rejects"] += len(members)
                group_no += 1; continue
            for (prompt, code, expected), h in zip(members, hashes):
                seen_p.add(h[0]); seen_c.add(h[1]); seen_norm.add(h[3])
                records.append({
                    "id": "v11trial-%s-%04d" % (category, made),
                    "category": category,
                    "generator_family": "train-v11/%s" % category,
                    "template_id": "train-v11/%s/t%d" % (category, template),
                    "contrast_group": group,
                    "prompt_sha256": h[0], "code_sha256": h[1],
                    "expected_output": expected,
                    "expected_output_sha256": h[2],
                    "normalized_code_sha256": h[3],
                    "normalized_prompt_sha256": h[4],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                        {"role": "assistant",
                         "content": "Voici :\n\n```uvi\n" +
                         code.rstrip("\n") + "\n```"}],
                    "generator_version": GENERATOR_VERSION,
                    "source": "synthetic:shion_data/"
                              "synthetic_v11_trial.py, execution-"
                              "verified (tree-walker + VM)",
                    "license": "GPL-3.0 (repo license); synthetic "
                               "template output"})
                made += 1
            stats["by_category"][category] = made
            key = "train-v11/%s/t%d" % (category, template)
            stats["by_template"][key] = \
                stats["by_template"].get(key, 0) + len(members)
            stats["accepted"] += len(members)
            group_no += 1
            if group_no > quota * 4:
                raise RuntimeError("génération v11 épuisée: " + category)
    stats["groups"] = len({r["contrast_group"] for r in records})
    stats["templates"] = sorted({r["template_id"] for r in records})
    stats["normalized_code_signatures"] = len(seen_norm)
    return records, stats


def group_split(records, val_count=300):
    """Split par groupe entier, déterministe, proportions par catégorie."""
    rng = random.Random(SPLIT_SEED)
    groups = {}
    for r in records:
        groups.setdefault(r["contrast_group"], []).append(r)
    by_cat = {}
    for g, rows in groups.items():
        by_cat.setdefault(rows[0]["category"], []).append(g)
    val_groups = set()
    for category, quota in TRIAL_PLAN["categories"].items():
        want = round(val_count * quota / TRIAL_PLAN["pool_total"])
        candidates = sorted(by_cat[category])
        rng.shuffle(candidates)
        got = 0
        for g in candidates:
            if got >= want:
                break
            val_groups.add(g); got += len(groups[g])
    train = [r for r in records if r["contrast_group"] not in val_groups]
    val = [r for r in records if r["contrast_group"] in val_groups]
    return train, val


def trial_manifest(records, train, val, stats) -> Dict:
    def digest(rows, field):
        return hashlib.sha256("".join(sorted(
            r[field] for r in rows)).encode()).hexdigest()
    return {
        "plan": TRIAL_PLAN,
        "generator_version": GENERATOR_VERSION,
        "seed": TRIAL_SEED, "split_seed": SPLIT_SEED,
        "counts": {"pool": len(records), "train": len(train),
                   "val": len(val),
                   "by_category": stats["by_category"],
                   "by_template": stats["by_template"],
                   "groups": stats["groups"],
                   "train_groups": len({r["contrast_group"]
                                        for r in train}),
                   "val_groups": len({r["contrast_group"]
                                      for r in val})},
        "hashes": {field: digest(records, field) for field in
                   ("prompt_sha256", "code_sha256",
                    "expected_output_sha256",
                    "normalized_code_sha256",
                    "normalized_prompt_sha256")},
        "generation_stats": {k: v for k, v in stats.items()
                             if k not in ("by_category", "by_template",
                                          "templates")},
        "templates": stats["templates"],
        "separation": "gabarits train-v11/* disjoints du panel "
                      "dev-v10/* par signatures normalisées "
                      "code+consigne ; collisions exactes "
                      "consigne/code/trace/groupe = 0 ; empreintes "
                      "éval épinglées filtrées ; split par groupe",
        "answers_or_weights_published": False,
    }


def dry_run() -> Dict:
    """Comptes/empreintes seulement : aucun entraînement, aucun score."""
    from shion_data.dev_panel import generate_panel
    from shion_data.eval_guardrails import (
        load_pinned_eval_filter, resolve_eval_filter_source)
    prompt_hashes, output_hashes, n_eval = load_pinned_eval_filter(
        resolve_eval_filter_source("/absent/tasks_public.jsonl"))
    panel, _ = generate_panel(
        eval_prompt_hashes=prompt_hashes,
        eval_output_hashes=output_hashes)
    records, stats = generate_trial_pool(prompt_hashes, output_hashes,
                                         panel)
    train, val = group_split(records)
    manifest = trial_manifest(records, train, val, stats)
    manifest["eval_filter_tasks"] = n_eval
    manifest["panel_cases"] = len(panel)
    # Longueur BPE mesurée (fusions du checkpoint v5) : 0 écarté exigé.
    try:
        from shion.bpe import ByteBPE
        from shion.train import _raw_encoder, build_completion_examples
        merges = ByteBPE.load(
            "shion_data/data/bpe_merges_synthetic.json")
        _, lengths = build_completion_examples(
            records, _raw_encoder(merges), TRIAL_PLAN["seq_len"])
        manifest["token_lengths"] = lengths
    except Exception as exc:  # dit tel quel, jamais inventé
        manifest["token_lengths"] = {"error": str(exc)}
    return manifest


if __name__ == "__main__":
    print(json.dumps(dry_run(), ensure_ascii=False, indent=2))
