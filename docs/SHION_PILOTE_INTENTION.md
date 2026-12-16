# Pilote Shion : apprendre les différences d’intention

Un seul entraînement supervisé, borné à 520 pas CPU depuis les poids **natifs
du Cycle 6**. Shion reste expérimental et désactivé par défaut. Aucun modèle
tiers, aucune modification du moteur ou de ses capacités, aucune reprise
automatique après l’évaluation.

## Contrastes et séparation des données

Le corpus ajoute 808 exemples de première main en 404 paires. Chaque paire
fait varier un détail : valeur, ordre, égalité au seuil, construction de
boucle, choix d’opération, présence du bloc courant ou titre cité. Les
exemples composés ajoutent des suites de trois états et des entrées
fournies par le banc. Les références de code sont vérifiées par le
parseur et la VM UVI, avec plusieurs entrées pour les programmes
paramétrés. Côté dialogue, la cible doit reprendre un fait demandé ou
dire que la source manque ; pour les traces demandées, le fait est
vérifié sur le vrai script. Les paires restent dans le même groupe lors
de la séparation entraînement/validation. Une partie du corpus C6 est
rejouée pour limiter la régression.

Les poids sont sélectionnés sur la perte de validation, pas sur les
bancs. Les deux bancs sont fixés avant l’entraînement : [repère
existant](SHION_INTENTION.md) (4 exercices, 14 cas et 4 dialogues) et
confirmation indépendante (8 exercices, 27 cas et 8 dialogues). Les
énoncés, entrées et corrigés d’évaluation n’entrent pas dans l’apprentissage.
Le même décodage borné évalue les poids C6 et pilote, sans référence ni
condition de réussite dans la génération. La VM d’évaluation n’utilise
aucun hôte, VFS réelle ou port IO. La passerelle refuse de recommander une
suite si le **nombre de contrats de code entièrement réussis** ou de
**dialogues exacts et concis** ne progresse pas sur chacun des deux jeux,
ou si l’exécution VM régresse. Elle ne relance jamais l’apprentissage.

## Reproduire sur Linux

```bash
python -m shion_native.pilot_intent verify
python -m shion_native.pilot_intent train --init /chemin/c6/best.pt --out /chemin/pilote
python -m shion_native.pilot_intent evaluate --checkpoint /chemin/c6/best.pt > controle.json
python -m shion_native.pilot_intent evaluate --checkpoint /chemin/pilote/best.pt > pilote.json
python -m shion_native.pilot_intent compare controle.json pilote.json
python scripts/check_uvi.py --benchmark 15
```

Le premier mode vérifie les oracles et les séparations sans PyTorch.
L’entraînement et l’inférence utilisent PyTorch localement, sans service
de modèle externe. Pour une interruption uniquement, le même répertoire
permet la reprise du même budget depuis son état AdamW, sans nouveau
cycle. Les poids expérimentaux ne sont ni inclus dans la branche, ni
déployés avec l’IDE.

## Résultats mesurés

| Jeu / poids | Parseur (exercices) | VM terminée (cas) | Intention (cas) | Intention (exercices complets) | Dialogue exact et concis |
|---|---:|---:|---:|---:|---:|
| Repère, C6 | 1/4 | 3/14 | 0/14 | 0/4 | 0/4 |
| Repère, pilote | 1/4 | 0/14 | 0/14 | 0/4 | 0/4 |
| Confirmation, C6 | 2/8 | 0/27 | 0/27 | 0/8 | 0/8 |
| Confirmation, pilote | 4/8 | 7/27 | 0/27 | 0/8 | 0/8 |

Le pilote ne franchit pas les critères sur les deux jeux. Ne pas proposer un autre cycle ni une activation sur la base de cette expérience.

Le checkpoint sélectionné au pas **520** a une perte moyenne de
validation de **0.3735** (contre **1.9543** au pas zéro), ce qui ne
mesure pas la généralisation. La comparaison porte sur le pilote complet :
le codec factuel ajoute des jetons au vocabulaire C6 ; ce protocole n’isole
pas causalement l’effet des paires et ne prétend pas éliminer toutes les
similitudes sémantiques entre corpus. Il contrôle les recouvrements exacts
et utilise un second banc rédigé indépendamment avant l’entraînement.

Checkpoint pilote (SHA-256) : `559e32aa685c057107e102e799f565fe0d3c592bb369bce76050943481cb68e3`.
[Rapports complets](shion-pilote-intention-cpu.json).
