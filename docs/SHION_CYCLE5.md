# Shion : Cycle 5, validation pendant le décodage

Shion reste une expérience désactivée par défaut. Ce cycle reprend uniquement
les poids natifs du Cycle 4. Il n’utilise ni modèle tiers, ni poids externes,
ni distillation. L’IDE et les permissions `@admin`, VFS et I/O sont inchangés.

## Vérification incrémentale

À chaque instruction terminée, le décodeur transforme le préfixe du plan en
source indentée et le soumet au véritable parseur UVI et au contrôle AST du
sous-ensemble sans capacités. Un `END` sans bloc, un `ELSE` déplacé, ou une
ligne mal indentée sont exclus avant d’entrer dans l’historique généré. Des
fermetures et un corps de sondage temporaires rendent un bloc ouvert parsable ;
ils ne sont jamais émis, ni utilisés comme cibles. La fin doit valider sans
complétion artificielle. En cas d’échec, Shion ne livre pas de code. Un plan
valide n’est pas nécessairement fidèle à la demande : la VM isolée vérifie
séparément la trace, les pièges et les constructions requises.

## Jeux et comparaisons

Le nouveau corpus d’entraînement comporte 360 exemples rédigés pour UVI
(questions contextuelles, erreurs localisées et compositions de code). Les
scénarios sont séparés par groupe avant entraînement. Le nouveau test gelé
comporte 33 demandes de code et 34 échanges de dialogue, ainsi que 8 cas
d’explication, de diagnostic, de correction ou d’optimisation. Plusieurs cas
sont des variantes d’une même famille : les 75 scores ne sont pas 75 preuves
indépendantes. Ni le nouveau test, ni un ancien test gelé ne participe au
choix du checkpoint. La qualité conversationnelle mesurée porte sur des
affirmations attendues et l’absence de contradictions ciblées ; ce n’est
pas une note humaine de fluidité.

On compare les poids natifs des Cycles 4 et 5 sur les mêmes questions neuves
avec les mêmes limites. La comparaison avec/sans contraintes à poids fixes
isole l’effet du décodage, et sépare taux de syntaxe valide, taux de fidélité
et dialogue. Les anciens jeux restent suivis pour la non-régression.

## Reproduire sur Linux

```bash
python -m shion_native.cycle5 --freeze
python -m shion_native.cycle5 --init <cycle4>/best.pt --out <cycle5> \
  --steps 720 --interval 180 --threads 7
python -m shion_native.cycle5 --evaluate <cycle4>/best.pt --baseline --threads 5
python -m shion_native.cycle5 --evaluate <cycle5>/best.pt --threads 5
python scripts/check_uvi.py --benchmark 15
```

La boucle ne publie que sur `uvi/v7-dev`. Un échec de la CI, du bootstrap ou
du banc, l’altération de `main` ou un incident bloquant arrêtent la suite.
Deux cycles sans progrès sur le même jeu gelé, malgré une nouvelle stratégie,
déclenchent un arrêt. Pour conclure au niveau visé, il faut deux cycles
consécutifs à au moins 90 % de syntaxe valide, 80 % de fidélité et 80 % de
dialogue, sur un repère gelé et sur un lot inédit d’au moins 30 cas par
modalité. Les scores ne changent pas à eux seuls la configuration de l’IDE.
