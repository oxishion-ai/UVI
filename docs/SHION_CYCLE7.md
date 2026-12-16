# Shion : Cycle 7, plans exécutables et reprise exacte

Ce protocole n’est utilisé que si les Cycles 5 et 6 n’ont pas rempli la
condition d’arrêt et si la CI du Cycle 6 est verte. Shion reste expérimental,
sans modèle ni poids tiers, et désactivé par défaut.

Le même parseur natif contrôle les lignes et les blocs à mesure que le modèle
forme un plan. En plus de ce contrôle, une proposition complète peut être
refusée si son exécution dans une VM isolée échoue. La recherche ne compare
jamais la sortie à un résultat attendu et classe toujours les propositions
restantes selon les probabilités du réseau. Elle se limite à quatre exécutions
par demande, sans accès hôte ; une plateforme sans VM isolée ne donne pas lieu
à un repli non vérifié. Ce filtre améliore au mieux l’exécutabilité, pas la
compréhension de l’intention. L’évaluation mesure séparément les deux.

Les nouveaux exemples d’apprentissage distinguent le script courant d’une
ancienne version ou d’un script absent, des sorties et des effets différents,
et des contrats courts à composer. Les 60 cas gelés couvrent 10 familles
distinctes par modalité (génération et dialogue), chacune déclinée trois fois.
Les réponses ne sont ni injectées dans les entrées ni employées pour classer
les candidats. Les poids du parent sont réévalués sur les mêmes nouveaux cas.
Une ablation compare le même faisceau avec et sans admission par la VM.

Le checkpoint de reprise interne est atomique et contient les poids complets,
l’optimiseur, les générateurs aléatoires et les compteurs ; il est distinct du
meilleur checkpoint expérimental d’inférence. Un changement du jeu, du parent,
de la configuration ou des hyperparamètres est refusé pour la reprise.
Hors corpus et meilleure perte de validation restent deux mesures distinctes.

```bash
python -m shion_native.cycle7 --freeze
python -m shion_native.cycle7 --init <cycle6>/best.pt --parent-sha <sha256> --out <cycle7>
python -m shion_native.cycle7 --evaluate <cycle6>/best.pt --baseline
python -m shion_native.cycle7 --evaluate <cycle7>/best.pt
python -m shion_native.resume_selftest
python scripts/check_uvi.py --benchmark 15
```
