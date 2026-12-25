# Run Micro BPE (PR #6)

> **Reconstruction 18 déc. 2026 (revue Ylan PR #6)** : la branche a été
> reconstruite sur les dernières #4 (`cc473fd`, reprise exacte) et #5
> (`101796d`, tokenizer synthétique propre), ajouts isolés de #6
> réappliqués. Les chiffres du run ci-dessous sont ceux du run
> historique publié (non relancé : aucun gain de score revendiqué) ;
> la reprise exacte avec BPE est désormais testée en A/B (13 micro-pas,
> accumulation 3, interruptions 6/7, poids et moments strictement
> égaux), et les anciennes fusions mixtes sont refusées par empreinte.

Premier entraînement Micro de bout en bout sur identifiants BPE, données
**synthétiques v7 vérifiées uniquement**. Le corpus historique
`shion/corpus/*.txt` (matériel d'Axel, GPLv3, mais déprécié : motifs UVI
dépassés — décision d'Axel du 18 déc. 2026) n'a été ni entraîné ni lu,
ni pour le modèle ni pour le tokenizer. Le jeu d'évaluation PR #3 est
eval-only et n'a jamais été entraîné. Shion reste désactivé par défaut ;
aucun checkpoint n'est commité dans le dépôt.

## Configuration

- Modèle : Micro, 19,667,328 paramètres, RoPE activé,
  tokenizer BPE vocabulaire 2048 (1788 fusions,
  empreinte `ea828c801a5e71ae70473c98f9fbeaf5885068f8c58ae2bb3a00d22d0855c41b`).
- Données : 4000 enregistrements synthétiques régénérés
  (graine 20261219, sha256 `e2ab851ec1a69ffb70c8775bdbb77fb9c740f98c2435976fb6984755d1a4fb1d`, conforme au manifeste
  PR #5), partage disjoint 3600 train / 400 val
  par enregistrement, format `Q: … / R: …` de l'inférence.
- Fusions BPE apprises sur 400 textes d'entraînement
  synthétiques échantillonnés (stride 9, 247130 caractères) ;
  compression sur la validation jamais entraînée :
  248233 octets → 34581 jetons = **7.178×**.
  (Le 6,53× de la PR #5 incluait le corpus historique ; ce chiffre-ci est
  synthétique uniquement et n'est pas directement comparable.)
- Entraînement : 1 000 micro-pas, séquences de 128 jetons
  (128 000 jetons vus, 323458 jetons d'entraînement au total),
  accumulation 4 (250 pas d'optimiseur), LR 1e-3 warmup 10 + cosinus,
  clipping 1,0 (248 clippings), CPU NumPy,
  2013 s d'entraînement,
  2275 s au total avec génération et éval.
  Un premier essai de 120 pas avait échoué à sauvegarder l'état de
  reprise sur un /tmp plein après l'entraînement ; ce run-ci est complet.

## Résultats

- Perte d'entraînement (moyenne des 10 derniers micro-pas) :
  7.7450 → **3.1489**.
- Perte de validation (400 enregistrements jamais entraînés,
  4 fenêtres déterministes) : 7.7224 →
  **3.0269**, en baisse régulière sur tout le run.
- Évaluation PR #3, sous-ensemble stratifié de 20 tâches
  (4 par catégorie, réponses privées utilisées pour la notation
  uniquement) : **0/20 réussies,
  0 parse valide**. Le modèle a appris la forme de surface des gabarits
  (en-tête `@UVI` / `@SYNTAX INDENT`, blocs ```uvi) mais ne produit
  encore aucun programme syntaxiquement valide sur des consignes
  inédites. C'est le résultat attendu à 128 000 jetons vus ; je ne
  prétends pas le contraire.

## Échantillons de génération (verbatim, température 0,2)

Prompt : Écris un programme UVI qui affiche les nombres pairs de 1 à 10.

```text
```

```uvi
@UVI
@SYNTAX INDENT
jauge = 2
~ >= 5
! "er(Q: Voici un programme UVI v7 existant :
```

Prompt : Écris un programme UVI qui compte de 1 à 5 dans `compteur`, puis affiche `compteur`.

```text
R: Voici le programme :

```uvi
@UVI
@SYNTAX INDENT
mot = "e : retrait
! "retrait
    ! "la
Trouve l'erreur, corrige-la et renvoie le programme complet corrigé :
```uvi
@UVI
@SYNTAX INDENT
jauge = 4
! "retrait mabsent"
```
```

Prompt : Explique ce programme UVI v7 :
```uvi
@UVI
@SYNTAX INDENT
x = 3
! x * 2
```

```text
` affichter la re test t ajoute 6 à ajoute 2 à un `m`mé`m`m`m`, re ce` m>`. Écris le programme entier (en-tête `@UVI` puis `@SYNTAX INDENT`) dans un bloc ```uvi.
R: Voici le programme :

```uvi
@UVI
@SYNTAX INDENT
jauge = 66
! "retrait=2
! "réserve={réserve}"
```
```

## Reproduction

```bash
python -m shion_data.micro_bpe_run --steps 1000 --seq-len 128 \
    --grad-accum 4 --lr 1e-3 --warmup-steps 10 --vocab-size 2048 \
    --eval-tasks <checkout PR #3>/eval_v7/tasks_public.jsonl \
    --eval-answers <réponses privées PR #3> \
    --eval-harness-dir <checkout PR #3>
```

Le rapport JSON complet (courbes, échantillons, détail éval par
catégorie) est écrit dans le dossier de sortie du run.
