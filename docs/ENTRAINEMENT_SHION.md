# Shion : entraînement du modèle natif

Shion est un décodeur Transformer causal à poids initiaux aléatoires. Il génère
le texte token par token ; il n'appelle ni API de modèle ni modèle pré-entraîné.
Le tokenizer lossless conserve les octets UTF-8 et l'indentation ; son vocabulaire
est appris sur le seul jeu d'entraînement. PyTorch est une bibliothèque de calcul,
pas une source de poids. L'IDE peut toujours lire et diagnostiquer du code avec
les outils UVI, même si aucun checkpoint génératif n'est installé.

Le décodeur est distinct des outils de confiance : le vrai parseur produit
l'AST et les diagnostics, et une VM sans capacités hôtes sert à contrôler les
programmes du banc. Chaque candidat évalué est isolé dans un processus Linux
avec limites de mémoire, de temps CPU et de durée. On n'exécute jamais une sortie arbitraire sur l'IDE pour
l'évaluer. Les accès VFS, ports d'E/S, importations et blocs `@admin` ne sont pas
ouverts pour ce banc. Deux programmes donnant les mêmes résultats sur ce banc
ne sont pas prouvés équivalents pour toutes leurs entrées. Le vérificateur de
l'éditeur ne doit pas présenter une proposition du modèle comme une correction
certaine ou l'appliquer à la place du lecteur.

## Reproduire sur CPU

Depuis la racine du dépôt, avec Python 3.11 ou 3.12 sur Linux (WSL convient) :

```bash
python -m venv .venv-shion
source .venv-shion/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m shion_native.selftest
python -m shion_native.data --out shion-corpus
python -m shion_native.train --out shion-runs/cpu-v1 --steps 900 --eval-every 150 --batch 8 --threads 8
python -m shion_native.train --evaluate shion-runs/cpu-v1/best.pt --threads 4
```

Adapter le nombre de threads aux cœurs disponibles. Les commandes d'entraînement
et de test reconstruisent le corpus versionné ; la commande de préparation écrit
en plus les JSONL et leurs empreintes. L'entraînement journalise la perte
d'entropie croisée, supervise uniquement les réponses, et ne consulte jamais
le score du jeu de test pour choisir le checkpoint. Le meilleur checkpoint
contient le vocabulaire, la configuration, les poids et la provenance ; le fichier
`metrics.json` conserve la courbe. Il s'agit d'un checkpoint d'inférence, pas
de reprise exacte de l'optimiseur. Le seed, la version de PyTorch, l'empreinte
du corpus, les hyperparamètres et le moteur sont tracés. Cela permet de
rejouer le protocole ; on ne promet pas des poids identiques entre CPU et GPU.
Ne chargez que les checkpoints provenant d'une source de confiance ; les poids
du pilote ne sont pas inclus dans le dépôt ou l'APK.

## Entraîner sur GPU ou Colab

Sur Colab, sélectionner un environnement d'exécution GPU, travailler sur un
clone de la branche et contrôler le périphérique avec
`python -c 'import torch; print(torch.cuda.is_available())'`. Installer
`requirements-shion.txt` dans un environnement isolé si la version fournie
ne correspond pas. N'utiliser ni importer de poids tiers.
Pour reproduire la taille du pilote, remplacer `--threads 8` par
`--device cuda --threads 2` et conserver les autres paramètres. Si la mémoire
GPU manque, réduire `--batch` ; documenter alors ce changement.

Une configuration plus ample, **à expérimenter**, est
`--width 768 --layers 16 --heads 12 --context 512 --batch 4 --device cuda`
(environ 114 millions de paramètres). Le corpus doit d'abord être élargi
avec des scripts complets et des dialogues originaux, puis les données de
test indépendantes renouvelées avant comparaison. Augmenter seulement les
paramètres ou répéter les mêmes exemples ne produit pas un bon agent de
conversation. Ne pas traiter les scripts privés des utilisateurs comme
corpus par défaut. Exporter le dossier du run vers un stockage qu'on contrôle
avant la fermeture de la session Colab. Ce chemin GPU n'a pas été exécuté
lors du pilote CPU.

## Protocole d'évaluation

- Génération et correction : parser le programme, l'exécuter sous garde dans
  la VM, puis comparer la sortie attendue et les constructions exigées.
- Optimisation : même résultat et mêmes variables observées, avec moins
  d'instructions VM, sur les cas couverts. Ce n'est pas une preuve générale.
- Explication : trace attendue et mots-clés factuels. Diagnostic : code d'erreur
  et coordonnées exactes du parseur. Dialogue : quelques éléments vérifiables ;
  ce score ne juge ni cohérence prolongée ni qualité de rédaction.
- Publier séparément les résultats sur le jeu synthétique par familles et sur
  les cas écrits indépendamment. Avant toute activation par défaut, viser au
  moins 95 % de code analysable et 85 % de fidélité fonctionnelle sur un
  futur lot indépendant d'au moins 100 cas ; vérifier les refus hôtes et faire
  relire en aveugle des conversations multi-tours. Ce ne sont pas des scores
  déjà atteints.

Les premiers chiffres reproductibles sont consignés dans
[SHION_PILOTE_CPU.md](SHION_PILOTE_CPU.md).
