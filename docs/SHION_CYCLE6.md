# Shion : Cycle 6, contrastes et recherche bornée

Shion reste expérimental et désactivé par défaut. Ce cycle poursuit les poids
natifs du Cycle 5, sans LLM, distillation ou poids tiers.

## Nouvelle stratégie

Les exemples d’entraînement rapprochent deux demandes qui partagent le même
vocabulaire mais exigent des réponses opposées ou des structures différentes.
Le modèle doit apprendre quelle contrainte change : portée du bloc, ordre des
sorties, provenance d’un extrait ou dernière correction. La validation réserve
des groupes entiers et rend explicite le poids des nouveaux cas dans le choix
du checkpoint. Les jeux de test n’interviennent ni dans ce choix ni dans
l’optimisation.

Le corpus contrastif reçoit aussi 224 exemples génériques d’apprentissage sur
les routines, les chaînes et l’arrêt dans les blocs. Le plan expérimental v2
peut désormais exprimer ces constructions UVI existantes, notamment
`@STOP`. Ce dialecte est réservé à la recherche de ce cycle : il n’élargit
ni l’API de l’hôte, ni les possibilités de lire ou écrire sur le système.

Le décodage expérimental explore un petit faisceau de plans proposés par
Shion. Chaque préfixe utilise la même vérification incrémentale que le Cycle 5.
Un plan doit atteindre sa fin explicite et rester valide sans complétion
artificielle. Le classement repose sur les probabilités du réseau avant masque,
avec départage déterministe ; ce classement peut favoriser les plans courts.
La borne de calcul et les refus sont publiés. Le résultat attendu du test
n’entre jamais dans le choix d’un candidat. La VM isolée mesure ensuite la
fidélité ; ni la recherche ni l’évaluation ne débloquent les capacités de
l’hôte.

## Évaluation

Le repère gelé du Cycle 5 reste inchangé. Le nouveau lot comporte 36 cas de
génération et 36 de dialogue, chacun réparti sur 12 familles et trois variantes
par famille. Le parent Cycle 5 est évalué sur ces mêmes cas. L’ablation utilise
les mêmes poids, le même dialecte et les mêmes règles syntaxiques, mais
change la largeur de recherche de un à trois candidats, avec budget borné. Les verdicts distinguent validité structurelle, fidélité comportementale
et dialogue ; le dialogue n’est pas évalué par un LLM juge.

```bash
python -m shion_native.cycle6 --freeze
python -m shion_native.cycle6 --init <cycle5>/best.pt --parent-sha <sha256> --out <cycle6>
python -m shion_native.cycle6 --evaluate <cycle5>/best.pt --baseline
python -m shion_native.cycle6 --evaluate <cycle6>/best.pt
python scripts/check_uvi.py --benchmark 15
```
