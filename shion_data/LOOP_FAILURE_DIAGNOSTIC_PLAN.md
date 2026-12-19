# Plan diagnostic échecs DEF+WHILE / DEF+condition-boucle

Feu vert Axel (2026-12-19) après le comparatif CPU unique
Qwen2.5-Coder-7B / Micro v5 (24+24, agrégé côté revue) :
Micro parse 21/24 run 11/24 fidélité VM 0 conformité complète
0/24 ; Qwen parse 11/24 run 9/24 fidélité VM 9/24 conformité
complète 9/24, dont 0/6 parse sur DEF+WHILE et 0/6 sur
DEF+condition-boucle.

Décisions d'Axel, relayées telles quelles :

1. Le 7B reste **uniquement une référence externe**, pas une
   dépendance du runtime UVI.
2. Les **24 cas du comparatif ne sont pas recyclés** : ni
   réutilisés en mesure, ni en entraînement.
3. On analyse d'abord les échecs sur les deux familles
   DEF+WHILE et DEF+condition-boucle **avant tout nouvel
   entraînement**.
4. **Shion reste désactivé** par défaut. Banc figé fermé,
   rien fusionné.

## Lot diagnostic distinct (plan seulement)

`shion_data/loop_failure_diagnostic_panel.py` génère et fige
16 cas neufs, 8 par famille, gabarits structurellement
différents des 24 du comparatif :

- `def_while_countdown_named` : compte à rebours WHILE,
  décrément jusqu'à zéro, retour = nombre de tours,
  deux paramètres.
- `def_condition_loop_cap_named` : condition dans la
  répétition avec plafond, branche descendante au-delà.

Tous à nom/signature exacts imposés, construction imposée,
appel hors exemples dans le contrôle sémantique, références
vérifiées interpréteur + VM. Manifeste hashes seuls commité
(`data/loop_failure_diagnostic_panel_manifest.json`), ancre
figée avant génération. Séparation vérifiée en signatures
normalisées prompt **et** code contre les 24 du comparatif,
le panel v10, le lot contrat 48 et le générateur v11 ;
empreintes épinglées du banc figé respectées.

## Protocole proposé (à relire par Ylan)

- 16 générations par backend, 32 maximum, aucun réessai,
  aucune réparation, aucun scaffold.
- Mêmes réglages épinglés que le comparatif des deux côtés ;
  exécutions séparées, même checkout complet, rapports
  scellés, agrégats et métriques par ID sans texte publié.
- Diagnostic principal : premier écart par étape
  (parse → en-tête DEF → en-tête de boucle → condition
  imbriquée → nom/signature → exécution VM → trace),
  par famille. `full_compliance` en secondaire, définition
  inchangée.
- Aucune inférence ni entraînement avant la revue de Ylan
  de ce plan et la preuve du lanceur à blanc.

## Lecture attendue

Si l'échec se situe à l'en-tête de boucle ou à l'imbrication,
le prochain lot d'entraînement éventuel ciblera cette forme
précise avec des gabarits neufs ; si l'échec est au nom ou à
la trace, la priorité change. Aucun entraînement n'est
décidé par ce plan.
