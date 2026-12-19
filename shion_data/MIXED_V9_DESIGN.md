# Lot mixte v9 — pool v5 copie exacte + v8 diversité

## Diagnostic

- Référence v5 (figé 40, T=0,2) : parse 36/40, run 32/40,
  `vm_faithful` 0/40, structural 5/19.
- v8 diversité seule (continuation v5, pool 3 000, 2 époques) :
  dev 60 AST structural 20 → 60/60, parse/run dev 60/60, mais
  figé parse 28/40, run 16/40, `vm_faithful` 2/40 dont les deux
  cas fidèles définissent et appellent une fonction sous un nom
  différent du nom imposé (structural 0/2 sur ces cas,
  intersection VM+structure 0/40). Régression d'exécution ouverte.
- Hypothèse v9 : la diversité seule a déplacé la distribution
  loin des consignes de copie exacte (noms/nombres imposés) qui
  faisaient la force d'exécution de v5. Un pool mixte équilibré
  doit récupérer l'exécution en gardant la structure.

## Lot (ablation propre contre v8)

- Même point de départ : checkpoint v5 de référence, migration
  déclarée de l'état plat dans le lanceur uniquement
  (`v8_train.migrate_legacy_state`), cœur `shion/train.py`
  validé PR #11 intact, reprise `phase` déclarée.
- Même budget que v8 : pool 3 000, 2 époques complètes sans
  remise, lot 4, accumulation 2, LR pic 2e-04, seq_len=256,
  completion-only, CPU uniquement. Seule la composition du pool
  change.
- Pool équilibré 1 500 exécution/copie + 1 500 diversité :
  - 1 200 v5 copie exacte (`synthetic_v5`, quotas proportionnels
    à 1 200, graine fraîche 20261227 : exemples nouveaux, pas un
    rejeu des exemples déjà entraînés en v5) ;
  - 300 paires contrastives nom imposé DEF/CALL (150 paires,
    graine 20261230) ciblant directement le défaut 0171/0175 :
    chaque paire ne diffère QUE par le nom imposé (même gabarit,
    mêmes paramètres, même corps ; 4 formes dont condition dans
    la fonction), nom copié exactement de la consigne dans DEF
    et CALL, vérifié sur l'AST ; vocabulaire de noms distinct
    du dev et de v5 ;
  - 1 500 v8 diversité (`synthetic_v8_diversity`, 250 par
    catégorie, graine 20261225 comme le lot v8).
- Split train/val par groupe entier, exact et équilibré par
  source : train 1 080 + 270 + 1 350, val 120 + 30 + 150
  (les paires contrastives ne sont jamais coupées).
- Séparation prouvée avant entraînement : 0 collision d'ID,
  consigne, code de référence et groupe contre le dev 60 mesuré
  ET le dev 120 de garde ; 0 empreinte consigne/trace commune
  avec le filtre éval épinglé (200 consignes/178 traces) ;
  0 doublon interne entre les deux moitiés ; exemples écartés à
  seq_len=256 mesurés avant entraînement, refus si > 0.
- Corpus historique `shion/corpus/` jamais lu, éval jamais
  entraînée, dev jamais entraîné, synthétique vérifié uniquement
  (tree-walker + VM dans les deux générateurs).

## Baseline liée (revue Ylan 6422957154)

La baseline dev v5 est remesurée avec le `v8_dev_measure` à jour
(liaison : SHA de l'état du checkpoint, empreintes des tâches
dev, réglages, graines, et empreintes des fichiers réellement
chargés pour l'inférence). Le précontrôle v9 (et v8 corrigé)
vérifie en plus, avant toute écriture :

- 60 vrais cas : `dev_n=60`, `n=60`, 60 lignes, IDs = dev 60
  régénéré, compteurs = sommes des lignes ;
- réglages exacts attendus (T=0,2/top_p=0,9/rep=1/max=160 et
  greedy), graines dev/génération attendues ;
- en `phase` : le SHA d'état de la baseline égale le SHA de
  `--resume`, et les empreintes des fichiers d'inférence
  correspondent aux fichiers du répertoire de `--resume` ;
- en `exact` : l'empreinte de la baseline et de l'état d'origine
  conservées dans le manifeste sont contrôlées (jamais comparées
  au checkpoint courant), avant toute réécriture ; le lanceur v9
  ne réécrit ni pool ni manifeste en `exact`.

## Protocole de mesure (Ylan)

1. Dev d'abord : baseline v5 liée mesurée avant entraînement
   (dev 60 formes inédites, AST, T=0,2/top_p=0,9/rep=1,
   graine 1234, + greedy).
2. Entraînement 2 époques complètes CPU.
3. Re-mesure dev 60 à décodage identique. Porte déclarée avant
   le run : le dev « progresse » si, à T=0,2, structural AST
   strictement supérieur à la baseline v5 ET parse et run au
   moins égaux à la baseline. Trace exacte et fidélité VM dev
   rapportées séparément.
4. Mesure figée 40 IDs (harnais corrigé `1f7957a`, IDs =
   sous-ensemble stratifié public déterministe) seulement si la
   porte dev passe ; brut/réparé séparés, fidélité/état/
   structure et intersection VM+structure séparés.
5. Aucun merge, `main` intact, Shion désactivé par défaut,
   annonce agrégée uniquement (aucune sortie détaillée, aucun
   corrigé, aucun poids).
