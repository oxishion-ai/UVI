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

## Pilote de révision avec entrées synthétiques

Sur la même base GGUF, comparer un brouillon produit avec le guide UVI à ce
même brouillon après **une** révision. Une requête distincte fabrique au plus
trois jeux d'entrées à partir de la seule consigne, sans voir le brouillon.
Les noms doivent apparaître dans la consigne et les valeurs sont des littéraux
bornés. Si le plan ne contient pas d'entrées utilisables, ne pas présenter une
exécution à vide comme un diagnostic : seul le parseur est consulté.

La VM isolée, sans capacités, produit les traces et indique quelles entrées
ont été modifiées. La révision voit ces observations, mais reçoit les traces
attendues d'aucun banc. Une correction qui dégrade un essai synthétique ou
modifie une entrée jusque-là préservée est rejetée. Une trace sans erreur ne
prouve pas à elle seule le respect de la consigne : après le choix du script,
les deux jeux figés mesurent indépendamment la trace exacte, l'état final et
les constructions exigées. Aucun score n'intervient dans le choix du script.
Ce pilote mesure la génération de code uniquement, pas le dialogue.

```sh
python -m shion_gpu.repair_experiment --guided --model /chemin/base-q4.gguf \
  --llama-server /chemin/llama-server --threads 7 --output resultats-guides
```

Résultat CPU (7 threads, 522 s ; brouillon → révision) :

| Jeu figé | Syntaxe valide | Exécutions | Cas fidèles | Scripts entièrement fidèles |
| --- | ---: | ---: | ---: | ---: |
| Référence | 3/4 → 3/4 | 11/14 → 11/14 | 4/14 → 4/14 | 1/4 → 1/4 |
| Confirmation | 6/8 → 6/8 | 21/27 → 21/27 | 7/27 → 7/27 | 2/8 → 2/8 |

Aucun script gagné ni perdu. Le planificateur a produit des entrées au format
accepté pour 11/12 consignes, mais a parfois confondu une variable résultat
avec une entrée ou donné un texte pour un entier. La seule révision retenue
a supprimé deux arrêts par limite d'instructions sur ses essais synthétiques.
Pour l'entrée `debut=5, ajout=3, tours=4`, elle affiche quatre fois `5` au lieu
d'afficher une fois `17`. Les 3 scripts entièrement fidèles s'exécutent sur
leurs essais synthétiques sans les faux diagnostics du pilote à vide, mais
des traces utiles ne suffisent pas à faire choisir une correction fidèle.
Cette option reste réservée au banc expérimental.

## Pilote expérimental : écrire le contrat avant le code

Shion demande d'abord au modèle de formuler un contrat depuis la consigne :
entrées déjà fournies, constructions attendues et traces exactes de deux à
trois exemples synthétiques. Si le contrat est indéterminé ou mal formé,
le pilote s'abstient sans générer de script. La génération n'est retenue
qu'après contrôle par le vrai parseur et la VM isolée : les essais vérifient
la trace, les nœuds demandés et la préservation des entrées.

Le contrat synthétique peut être faux ou incomplet. Pour mesurer la fidélité,
le comparatif utilise ensuite les deux jeux figés, sans jamais fournir leurs
corrigés au modèle. Ce pilote est hors APK, sans nouvel entraînement, et ne
modifie pas les droits de l'hôte. Il mesure seulement la génération de code.
Les tests unitaires rejouent notamment le cas où la VM affiche quatre fois
`5` au lieu d'un seul `17`.

```sh
python -m shion_gpu.contract_experiment --model /chemin/base-q4.gguf \
  --llama-server /chemin/llama-server --threads 7 --output resultats-contrat
```

## Corpus ciblé : portée, retour de fonction et preuves

```sh
python -m shion_gpu.contrast_scope --out contrast-scope-local
```

Le corpus ciblé contient 64 paires réparties par scénario avant la génération
des variantes. Deux scripts d'une même paire diffèrent sur le comportement,
par exemple afficher à chaque tour ou seulement après la boucle. Le moteur
UVI vérifie les traces, les constructions attendues et la conservation des
entrées. Le script de la variante opposée doit échouer à au moins un contrôle,
dans les deux sens. Les dialogues opposent une sortie exacte prouvée par la
VM à l’abstention motivée si le script courant manque.

L'export produit 104 exemples d'entraînement et 24 de validation. Les fichiers
`preferences-*.jsonl` sont des paires correct/incorrect pour un futur
entraînement par préférences ; le pilote SFT n'en a pas besoin. Les jeux
figés de fidélité et les jeux inédits restent des évaluations externes, pas
des exemples à donner au modèle. Ce corpus ne déploie pas de modèle dans UVI.
