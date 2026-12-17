# Shion : comparaison CPU sans réentraînement

Ce banc compare le même Qwen2.5-Coder-7B-Instruct Q4_K_M **sans**, puis **avec** un aide-mémoire UVI.7 dans le message système. Les poids sont inchangés. Il ne s'agit pas d'un GGUF Shion affiné, ni d'une activation par défaut. Aucun modèle distant ni GPU n'est utilisé pour l'inférence.

Le [GGUF officiel](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) de Qwen est pris à la révision `13fb94bfda8c8cf22497dc57b78f391a9acb426a`.
Fichier monobloc : `qwen2.5-coder-7b-instruct-q4_k_m.gguf` (4 683 073 536 octets).
SHA-256 : `509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c`.
Le téléchargement initial est distinct de l'inférence. Les poids ne sont pas inclus dans le dépôt.

```bash
python -m shion_gpu.context_experiment --model /chemin/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --llama-server /chemin/llama-server --threads 7 --output ./shion-comparatif-cpu
```

Le moteur d'inférence écoute uniquement en boucle locale en mode hors ligne.
Les deux variantes ont la même limite de génération (192 nouveaux tokens), le même contexte maximal (4 096 tokens) et une température nulle.
Le seul changement est l'aide-mémoire, dérivé du manuel, de la migration et de la documentation `@admin`. Trois exemples originaux sont vérifiés par la VM en tests. Le modèle ne voit ni les assertions, ni les sorties attendues, ni les corrigés des jeux figés.

Les résultats distinguent la validité du parseur, l'exécution sans erreur, la fidélité aux sorties et constructions attendues, et le dialogue factuel et concis.
L'exécution est limitée à la VM d'évaluation sans capacités ; le test ne change pas les protections de l'hôte.
Les mesures sont descriptives sur ces deux petits jeux et ne justifient pas à elles seules de déployer le modèle.

## Pilote : une autocorrection bornée

```bash
python -m shion_gpu.repair_experiment --model /chemin/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --llama-server /chemin/llama-server --threads 7 --output ./shion-revision-cpu
```

Chaque brouillon est généré avec le même aide-mémoire que le comparatif.
Un seul appel de révision reçoit la consigne d'origine, le brouillon et le
diagnostic du vrai parseur ou de la VM isolée (ou sa sortie brute si elle
termine). Le diagnostic ne dépend jamais des assertions, entrées, sorties,
états cibles ou corrigés des jeux d'évaluation. La VM de révision démarre
sans entrées : une exécution à vide n'est pas une preuve de fidélité et son
résultat peut ne pas s'appliquer à un script qui attend des entrées.

Le brouillon est gardé si la proposition ne peut pas être parsée, n'est
pas autorisée dans la VM sans capacités ou affaiblit un résultat VM
vérifiable. Le choix n'utilise pas le score final. Les deux jeux figés
vérifient ensuite séparément les deux versions des 12 programmes, sur
41 cas. Le dialogue est hors du périmètre de ce pilote. Aucun changement
dans le parseur, l'IDE, `@admin`, le VFS ou les ports d'E/S.
