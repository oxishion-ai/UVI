# Porte dev stricte — préenregistrement (avant tout autre run)

Suite à la revue Ylan 6423671788 (PR #13) : l'ancienne porte v9
(structural strictement supérieur, parse/run non inférieurs)
pouvait laisser passer un recul de fidélité VM si la structure
montait. Elle est remplacée, pour tout lot ultérieur, par la porte
ci-dessous, **figée le 2026-12-19 avant tout entraînement du
prochain lot**. Modifier un seuil après avoir vu le dev « après »
invalide la porte : nouveau préenregistrement requis, annoncé à
Ylan avant le run. Aucun ajustement sur les 40 IDs figés, aucune
nouvelle ouverture du figé sans porte passée. Décision d'Axel :
attendre le rejeu v8 de Ylan avant tout arbitrage de porte de
fusion ; ceci ne prépare aucun merge.

## Seuils (dev distinct, familles jamais entraînées, n ≥ 60,
décodage identique à la baseline, lignes par cas obligatoires)

Tous simultanément (`shion_data/dev_gate.py:strict_dev_gate`) :

1. **Intersection** VM fidèle + structure imposée, comptée sur le
   même cas : strictement supérieure à la baseline **et ≥ 4 cas**
   (v9 dev : 3/60).
2. **Fidélité VM** dev au moins égale à la baseline.
3. **Structure** AST au moins égale à la baseline — aucun échange
   structure ↔ fidélité dans un sens ni dans l'autre.
4. **Nom imposé** copié en DEF et CALL sur **tous** les cas à
   fonction, n ≥ 10 (v9 dev : 10/10 à conserver).
5. **Exécution non dégradée** : parse et run au moins égaux à la
   baseline, à réglages identiques (v9 dev : 60/58 à conserver
   si v9 est la baseline du prochain lot).

Entrée invalide = refus fail-closed : compteurs agrégés sans
lignes par cas, champ manquant, n baseline ≠ n après.

Le prochain lot ne démarre que si Ylan valide cette conception ;
le banc figé ne s'ouvre que si la porte passe intégralement.

Contrôle rétrospectif (à titre de calibration, pas de réécriture
de l'histoire) : appliquée aux lignes dev v5 → v9, la porte
échoue sur `intersection_at_least_min` (3 < 4) — v9 n'aurait pas
ouvert le figé sous cette règle. C'est le comportement voulu.

## Diagnostic du trou de transfert dev → figé (agrégat uniquement)

Aucune sortie, aucun corrigé, aucun poids. Dev v9 parfait en
structure (60/60, nom imposé 10/10) contre figé structural 3/19,
intersection 0/40. Analyse familles/registres/longueurs :

- **Familles disjointes en nature** : dev = 6 familles à
  construction unique (while_count, repeat_accumulate,
  if_else_label, loop_filter, nested_repeat, def_with_if,
  10 cas chacune). Figé = composed_instructions,
  state_conservation, ordered_traces, diagnostics,
  write_fix_complete — familles absentes du dev, dont
  diagnostics (réparer un programme fautif) et conservation
  d'état multi-entrées, jamais exercées en dev.
- **Longueur de consigne** : médiane dev ≈ 130 caractères
  (87–259) contre médiane figée ≈ 354 (276–527). Le dev ne teste
  pas les consignes longues/composées où le figé échoue :
  26 sorties fausses sur programmes qui s'exécutent.
- **Registres** : dev formel/récit réservés, mais gabarits courts
  à une seule construction ; la variété de registre ne compense
  pas l'absence de composition.
- **Où sont les positifs dev** : fidélité VM 3/60, uniquement
  def_with_if (3/10) ; les 5 autres familles 0/10 malgré
  structure 10/10 partout. Structure acquise ≠ trace exacte :
  le goulot restant est la copie exacte des valeurs/bornes dans
  des consignes composées, pas la forme.
- **Structure figée par catégorie** (brut v9) : composed 2/3,
  diagnostics 1/2, ordered_traces 0/6, state 0/4,
  write_fix 0/4 requis respectés. Les constructions manquent
  surtout là où elles sont noyées dans une tâche composée ou
  d'état — précisément ce que le dev à construction unique ne
  mesure pas.

Conséquence pour le prochain lot (à valider par Ylan) : dev
distinct élargi aux formes composées/état/diagnostic **sans**
reprendre les familles du figé, consignes longues, et porte
ci-dessus ; entraînement seulement après validation de la
conception. CPU uniquement, synthétique vérifié, corpus
historique jamais lu, éval jamais entraînée.

## Addendum v2 — fail-closed (revue Ylan 6424057408, 2026-12-19)

La v1 passait avec 60 IDs différents baseline/candidat, 60 copies
de la même ligne, `"false"` comme booléen VM, et 10 cas de nom
imposé retirés du dénominateur (`None`) ; aucun lanceur ne
l'appelait. La v2 (`dev-gate-v2-2026-12-19`, seuils inchangés)
exige avant tout seuil : manifeste dev figé (IDs uniques,
famille, empreintes SHA-256 consigne/code, applicabilité
structure/nom par cas, plan d'échantillonnage figé) ; panneau
exactement apparié des deux côtés, aucun doublon ; booléens
stricts (`type(x) is bool`), `None` seulement si non applicable
au manifeste ; implications parse -> run -> fidélité ;
identités de rapports identiques (réglages, graine, versions,
empreinte du manifeste, version de préenregistrement).
Intersection rapportée par famille. Le lanceur figé
(`v8_frozen_measure --dev-gate-report`, requis) recalcule la
porte via `require_frozen_opening` avant tout accès au banc :
refus par défaut sans rapport valide et passé, aucun booléen
précalculé n'est cru. Aucun entraînement avant validation Ylan
de cette v2 ; aucun choix à partir des 40 cas déjà consultés.

## Ancrage v3 (Ylan 6424085705)

La cohérence entre deux rapports ne constitue pas un ancrage.
`require_frozen_opening` exige trois ancrages indépendants du
rapport, refus par défaut si l'un manque ou désaccorde :
1. empreinte du manifeste dev enregistrée avant le run
   (`--expected-dev-manifest-sha256` du lanceur figé) ;
2. réglages effectifs épinglés du lanceur (décodage complet
   T=0,2/top_p=0,9/rep=1/fréq=0/ngram=0/max_new_tokens=160,
   graine 1234, harnais 1f7957a) — température 99, budget 1,
   graine 42 ou version arbitraire refusés même concordants ;
3. identité complète du checkpoint candidat (poids .npy +
   meta.json, tokenizer bpe_merges.json, empreintes séparées)
   calculée par le lanceur sur le dossier évalué.
Aucun entraînement ni ouverture du figé avant validation Ylan.
