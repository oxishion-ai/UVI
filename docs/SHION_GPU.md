# Shion 7B : entraînement GPU et export autonome (expérimental)

Base : [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct),
**7,61 milliards de paramètres**, [Apache 2.0 à la révision épinglée](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/blob/686220118f733b5fe32992d02604a41f3a45b585/LICENSE).
Cette base ouverte sert à l’entraînement et à la fusion. Le modèle Shion
est un dérivé attribué, pas un modèle tiers à installer en plus. La fusion
donne un modèle Transformers complet ; la quantification donne un seul
fichier de poids GGUF, qui ne nécessite que le moteur d’inférence local.
L’adaptateur QLoRA seul n’est pas autonome.

## Colab T4 16 Go

Ouvrir [le notebook](Shion_7B_Colab.ipynb) et sélectionner un runtime T4.
Le notebook lance une session bornée à 100 pas et ne souscrit à aucun plan.
Créer d’abord un dossier privé dédié dans Mon Drive et vérifier le compte et
les accès. Colab demande son autorisation de montage Google Drive ; le notebook
n’utilise que ce dossier. Le test écrit un fichier éphémère, le relit et le retire
avant le chargement du modèle. En cas d’échec, ne pas lancer l’entraînement.
L’équivalent en ligne de commande sur un espace durable déjà monté est :

```bash
python -m pip install -r requirements-shion-gpu.txt
python -m shion_gpu.corpus --out ./shion-corpus
python -m shion_gpu.train --train ./shion-corpus/train.jsonl \
    --validation ./shion-corpus/validation.jsonl --out ./shion-run \
    --steps 100 --context 1024 --checkpoint-every 25 \
    --checkpoint-dir "/chemin/prive/Shion-t4-100"
```

Conserver le PyTorch CUDA du runtime. La version bitsandbytes épinglée
contient le binaire CUDA 13.0. Avant de charger le 7B, le run vérifie
un passage avant/arrière NF4 en FP32 et sonde FP16 avec GradScaler ; il
consigne également la disponibilité **native** de BF16 (pas sur T4).
La sonde FP16 sur un petit tenseur n’établit pas la stabilité du 7B.
Le profil de production de cet essai garde les poids gelés en NF4
double quantification, mais calcule en FP32 avec des adaptateurs FP32,
sans autocast ni GradScaler. Prévoir environ 24 Gio libres, un lot
unitaire et une accumulation de 16. Le taux suit un cosinus sans
échauffement à zéro.

Les cinq premiers pas réels sur le corpus sont obligatoires et comptent
dans les 100. Chaque micro-lot doit produire une perte brute finie.
Chaque pas doit avoir une norme de gradients finie et non nulle,
un taux positif, et modifier effectivement un tenseur LoRA B surveillé.
Aucun pas ignoré ne compte. Les mêmes contrôles restent actifs ensuite ;
export et sauvegardes sont interdits en cas d’échec. La validation finale
doit aussi produire une perte finie.

Le premier jalon est enregistré dès le **pas 5** si les cinq mises à jour
sont validées. Les jalons suivants restent 25, 50, 75 et 100. Ils copient l’adaptateur, l’optimiseur, le
planificateur, l’état Trainer, le RNG et la preuve des cinq premiers pas.
Chaque copie est relue et vérifiée par SHA-256. Après une coupure, utiliser
un nouveau `--out`, le même dossier durable et les mêmes code, données et
options, puis ajouter `--resume`. **Les anciens checkpoints FP16 ne sont
pas réutilisables**. Ne pas lancer deux runtimes sur un même dossier.
Démarrer la nouvelle version du pipeline dans un dossier privé neuf : l'identité
du run inclut le code et son calendrier de sauvegarde.
Les lignes horodatées `SHION_UPDATE_OK`, `SHION_CHECKPOINT_START` et
`SHION_CHECKPOINT_OK` distinguent le dernier pas vérifié du dernier
checkpoint vérifié. Conserver le journal et les sauvegardes hors du disque
éphémère de la machine louée.
La perte de validation est mesurée après le 100ᵉ pas ; les deux bancs
gelés ne servent pas à sélectionner les poids. L’assistant est supervisé sur sa **dernière réponse seulement**,
EOS inclus ; historique, système et consigne sont masqués. Les traces
et diagnostics de référence sont vérifiés par le moteur UVI, et les
groupes des jeux de test sont écartés. Le manifeste hache les partitions
et les bancs, sans prétendre détecter tout recoupement sémantique.
Si le réglage de mémoire échoue, essayer `--context 512` dans une nouvelle
exécution explicitement choisie. Ne pas supprimer le premier journal.
Conserver `adapter/` et `training.json` ensemble, idéalement tout le dossier
`shion-run/` dans un espace privé durable avant de fermer Colab.

## Préparation Linux hors Colab

Avant de louer une GPU, vérifier le mécanisme de reprise sur CPU, sans
téléchargement de modèle, avec Python et PyTorch 2.8 plus les dépendances
Transformers/PEFT épinglées :

```bash
python -m shion_gpu.resume_selftest
```

Le test coupe un processus juste après la sauvegarde du pas 5, reprend dans
un processus neuf et compare au pas 6 avec un entraînement ininterrompu.
Il compare l'adaptateur LoRA, l'optimiseur, le planificateur et les états RNG.
Ce test utilise un modèle synthétique et AdamW sur CPU : il ne valide pas
le plein 7B, l'état de l'optimiseur paginé CUDA ou le disque de l'hébergeur.

Sur la machine GPU, employer une image Linux dont PyTorch CUDA reconnaît
la carte (par exemple des roues CUDA 12.8 ou compatibles pour RTX 50).
Vérifier l'espace libre réellement alloué, les versions PyTorch/CUDA et
l'écriture sur l'espace privé durable avant de charger le 7B. Le même
exemple `shion_gpu.train` ci-dessus s'applique hors Colab. Réserver au moins
75 Gio libres pour entraîner puis exporter sur la même machine (en pratique,
allouer environ 100 Go pour garder de la marge) ; sinon séparer les deux.
Les poids exportés et leur somme SHA-256 doivent être copiés et vérifiés
hors de la machine louée avant de la libérer.

## Fusion et quantification sur Linux

Prévoir une machine avec **24 à 32 Gio de RAM hôte et au moins 75 Gio libres**,
en plus d’un runtime Python avec les dépendances GPU installées (CUDA
n’est pas nécessaire à la fusion intégrale FP16). Sur un runtime T4 avec
environ 12 Gio de RAM hôte, l’alternative suivante traite les shards
safetensors par fragments et conserve le type natif des poids d’origine :

```bash
python -m shion_gpu.stream_merge --adapter ./shion-run/adapter \
  --out ./Shion-Transformers --threads 2 --chunk-rows 256
```

Utiliser l’une des deux fusions, pas les deux. La fusion par fragments
préserve les poids non modifiés et a été comparée bit à bit à PEFT sur
un petit modèle de test (FP32, FP16 et BF16). Cela ne mesure pas encore
le pic mémoire du vrai 7B. Le budget de disque de 75 Gio s’applique
toujours à l’ensemble fusion et conversion GGUF.

```bash
python -m shion_gpu.export merge --adapter ./shion-run/adapter --out ./Shion-Transformers

git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach 1579b02545274244eb159d204218d8dfab37baf0
cmake -S llama.cpp -B llama-build -DCMAKE_BUILD_TYPE=Release
cmake --build llama-build --target llama-quantize llama-server -j 4
python -m pip install ./llama.cpp/gguf-py 'sentencepiece<0.3.0'

python -m shion_gpu.export gguf --model ./Shion-Transformers --llama-cpp ./llama.cpp \
    --quantizer ./llama-build/bin/llama-quantize --out ./Shion-GGUF
```

Recharger les poids d’origine **non quantifiés** pour fusionner l’adaptateur
en FP16, sans conserver de dépendance à PEFT. Le convertisseur produit
un GGUF intermédiaire FP16, quantifié ensuite en **Q4_K_M** ; le script
contrôle le type GGUF et les tenseurs quantifiés. Les manifestes identifient
la révision amont, la licence, la modification et l’empreinte des poids
GGUF. Garder la licence et la provenance avec l’export ; ce pipeline
n’entérine aucune promotion automatique dans l’IDE.

## Deux jeux d’évaluation gelés

```bash
python -m shion_gpu.evaluate --backend hf --model ./Shion-Transformers > shion-hf.json
python -m shion_gpu.evaluate --backend gguf --model ./Shion-GGUF/Shion-UVI-Q4_K_M.gguf \
    --llama-server ./llama-build/bin/llama-server --gpu-layers 0 > shion-gguf.json
```

Les deux backends décodent sans échantillonnage et n’obtiennent que la
consigne. Le moteur vérifie le code sur le vrai parseur et en VM isolée
sans capacité hôte ; le dialogue est évalué sur faits, contradictions et
concision. Le premier banc comprend 4 exercices/14 cas et 4 dialogues ;
le second 8 exercices/27 cas et 8 dialogues. Le score livré est celui du **GGUF autonome sauvegardé hors Colab** ;
vérifier son SHA-256 avant la mesure. L’inférence s’effectue sur CPU, sans
autre modèle ni accès réseau externe ; le backend HF reste un contrôle
facultatif de l’effet de la quantification. Conserver l’empreinte du GGUF testé et
les JSON avec les résultats. Un modèle testé reste désactivé tant que ses
résultats n’ont pas été validés. Ni le moteur UVI ni les règles @admin, VFS
ou ports IO ne sont modifiés.

## Vérifications réalisées

Le contrôle local a encodé les **9 898 exemples d’entraînement et 931
de validation** avec le vrai tokenizer à la révision choisie, sans
troncature à 1 024 jetons. Un essai CPU sur de petits poids **synthétiques**
a validé la fusion, le chargement Transformers hors ligne, la conversion
et quantification GGUF Q4_K_M et une requête locale à llama.cpp. Ce n’est
pas un entraînement ni une évaluation du 7B. L’environnement disponible ici n’a pas de GPU CUDA ;
aucun score GPU ou score du Shion 7B n’est publié dans ce guide.
