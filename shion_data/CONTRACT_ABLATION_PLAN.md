# Ablation contrat minimal — fiche de plan (Ylan 7871782172)

Aucun nouveau poids, aucun entraînement, banc figé fermé.
**Aucune inférence avant la revue de Ylan de cette fiche.**

## Question

Le 29/30 DEF+CALL contre 0/30 noms imposés (v11, panel v10)
justifie une ablation sans nouveaux poids : un contrat minimal
dérivé uniquement de la consigne améliore-t-il l'exécution, pas
seulement la syntaxe ?

## Contrat minimal

`shion_data/instruction_scaffold.py` : extraction déterministe de
la seule consigne — nom exact et signature DEF, entrées explicites
avec valeur et type, état à préserver, forme de sortie (libellés,
uniquement les lignes demandées, dans l'ordre). Aucune trace
attendue, aucune référence, aucune valeur absente de la consigne.
Contrôles synthétiques : `tests/test_instruction_scaffold.py`
(7 tests : extraction, minimalité, variation nom-seul du contrat,
type chaîne, déterminisme, aucune valeur inventée).

## Lot dev neuf, figé avant inférence

`shion_data/contract_ablation_panel.py`, manifeste hashes seuls
`data/contract_ablation_panel_manifest.json`, empreinte ancre
`fe9e01a4…` : 48 cas, 4 familles × 12 (DEF seuil nommé, DEF
boucle nommé, état protégé en boucle, diagnostic seuil à
l'égalité), 24 cas à nom imposé. Disjoint du banc figé
(empreintes épinglées prompt+trace), du panel v10 et du corpus
v11 en signatures normalisées (0 collision vérifiée, contrôle
v11 ancré sur son générateur). 48 consignes distinctes, mais
seulement 4 gabarits de prompt normalisés : mesure ciblée, pas
de généralisation. Lanceur distinct
`contract_ablation_evaluator` (ancre 48 validée avant
génération, chemin 4×48 prouvé au backend factice, seul le
prompt varie avec/sans contrat, checkpoints v5/v11 attendus
vérifiés par identité épinglée avant chargement — v5 référence
baseline, v11 rapport de l'essai unique, distinctes, échange ou
checkpoint quelconque refusés ; réglages réellement transmis
enregistrés par appel). Contrôle seuil sémantique dessus/dessous
(diagnostic : entrée `mesure` variée seuil−1/seuil/seuil+1, reste
intact ; DEF seuil : appel ajouté au-dessus du seuil) : `==` ou
`>` au lieu de `>=` échouent, régressions testées. Rapport :
agrégats appariés par famille, par paire nom-seul (deux membres
conformes /12) et état protégé avec dénominateur applicable
(/12), perdus/gagnés brut→contrat par checkpoint. Séparation
v11 vérifiée avec le même normaliseur des deux côtés. Références vérifiées par exécution,
jamais entraîné.

**Contrôle nom-seul** : 12 paires (6 seuil + 6 boucle) identiques
en tout sauf le nom imposé ; sortie attendue identique dans la
paire. Si le contrat aide la copie du nom, les deux membres de
chaque paire doivent suivre leur nom respectif.

## Budget et critères figés

- 4 mesures : v5 brut, v5 + contrat, v11 brut, v11 + contrat.
- Mêmes 48 cas, décodage identique épinglé (T=0,2, top_p=0,9,
  rep=1, max_new_tokens=160, graine 1234), une génération par
  cas, sans réparation silencieuse ni nouvelle tentative.
- Budget total : 192 générations, aucun autre run sans nouveau
  plan relu.
- Critères rapportés en agrégats appariés par famille et
  perdus/gagnés : noms DEF/CALL imposés (/24, et par paire
  nom-seul), parse, run, fidélité VM dev, structure,
  intersection VM+structure, état protégé.
- Lecture préenregistrée : le contrat est utile si, à checkpoint
  égal, run et/ou intersection montent sans recul parse ; un gain
  de seuls noms/structure sans exécution ne suffit pas.
- Porte stricte et banc figé inchangés ; ce lot ne les ouvre pas.

## Correction de provenance (diagnostic v5)

Ventilation VM v5 corrigée : 26 scripts parsés non exécutés =
`EXPR_EVAL_FAILED` 18 + `UNKNOWN_FUNCTION` 6 + `NOT_A_ARRAY` 1 +
`INDEX_OUT_OF_BOUNDS` 1. Le 19+6+2=27 publié comptait un
`EXPR_EVAL_FAILED` en trop ; aucun recouvrement entre kinds
(chaque script a un seul kind de diagnostic).
