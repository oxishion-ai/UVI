# Shion : protocole du Cycle 2

Le Cycle 2 prolonge le Transformer natif du Cycle 1. Le checkpoint initial
est celui que le projet UVI a lui-même entraîné à partir de poids aléatoires.
Son SHA-256 est vérifié avant l'entraînement. Ni modèle tiers, ni service
d'inférence externe, ni distillation. Le checkpoint obtenu reste
**expérimental et désactivé par défaut**.

## Ce qui change

- 1 800 exercices de génération de code en français, issus de 12 familles
  de programmes paramétrés. Leur AST et leurs sorties de référence sont
  vérifiés avec UVI et des résultats attendus indépendants.
- 405 exemples de dialogue : 90 réponses rédigées et 315 cas paramétrés ;
  les dialogues couvrent la syntaxe, les sorties de scripts et les rappels de
  contexte. Les exemples sont répartis par groupe avant entraînement.
- Pendant la génération de code, le prétraitement associe les nombres
  présents dans la demande à des marqueurs locaux et les rétablit dans la
  réponse. Il ne voit jamais le résultat attendu. Le réseau choisit les
  opérations, la structure du script, les nombres à réutiliser et leur
  emplacement. Le protocole ne relance pas le modèle en cas d'échec.
- Échantillonnage ciblé autour de la génération et du dialogue, avec des
  exercices du Cycle 1 rejoués pour conserver diagnostics, corrections,
  explications et optimisations. La sélection du checkpoint utilise la
  moyenne des pertes de génération et de dialogue en validation, sans
  consulter les jeux de test.

## Reproduire sur Linux

Utiliser la version du dépôt qui contient ce protocole et le checkpoint
`shion-pilote-cpu.pt` du Cycle 1 (voir [son bilan](SHION_PILOTE_CPU.md)).
Installer les dépendances facultatives selon
[le guide d'entraînement](ENTRAINEMENT_SHION.md).

```bash
python -m shion_native.cycle2 --init /chemin/shion-pilote-cpu.pt --out shion-runs/cycle2 --steps 1200 --interval 200 --threads 8
python -m shion_native.cycle2 --evaluate /chemin/shion-pilote-cpu.pt --focus --threads 4
python -m shion_native.cycle2 --evaluate shion-runs/cycle2/best.pt --threads 4
```

Le test gelé (444 cas) reste identique au Cycle 1. Les 21 cas de dialogue
de ce test mesurent surtout le rappel de contexte, pas la capacité à
parler d'UVI en général. En complément, un lot distinct de 8 demandes de
code et 12 dialogues UVI, rédigés séparément, ne participe ni à
l'entraînement ni au choix du checkpoint. Sur ce lot limité, le score de
dialogue vérifie des faits et marqueurs précis ; il ne suffit pas à valider
l'aisance d'une conversation longue.

La génération est mesurée sur la sortie rétablie du pipeline, sans
réponse modèle de secours, correction automatique ou relance. Un script
doit être analysable, s'exécuter dans la VM isolée et satisfaire le test
fonctionnel, y compris les constructions UVI exigées. Cette comparaison
ne prouve pas une équivalence pour toutes les entrées. Le périmètre et
les permissions de l'éditeur, des ports, du VFS et de `@admin` ne changent
pas. Un checkpoint Cycle 1 reste lisible par le serveur actuel, et tous
les checkpoints pilotes nécessitent une activation explicite.
