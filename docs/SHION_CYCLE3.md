# Shion : protocole du Cycle 3

Le Cycle 3 continue le checkpoint natif mesuré du Cycle 2, identifié par
SHA-256. Aucun poids de départ, professeur, modèle ou service tiers n'est
ajouté. Le résultat reste expérimental et **désactivé par défaut**. Le
moteur UVI et les autorisations de l'hôte ne sont pas modifiés.

## Hypothèse testée

Au Cycle 2, aucun des huit programmes composés indépendants n'est passé
au parseur ; six ont échoué sur la largeur du retrait. Le Cycle 3 remplace
l'apprentissage du retrait comme une série d'espaces par un jeton de
profondeur par ligne. Dans la variante guidée, le décodage de génération
force l'en-tête `@UVI` et limite la largeur et les transitions du retrait.
Les tokens sont ensuite rendus en espaces. La ligne, l'opération et ses
arguments restent choisis par le modèle. Ce filtre n'est ni le parseur ni
une garantie de syntaxe ou d'intention. Les deux variantes du même
checkpoint, avec et sans masque de retrait, sont mesurées.

Le corpus ajoute des combinaisons de fonctions, tableaux, boucles et
branches dont les sorties de référence sont vérifiées dans la VM UVI,
et des conversations françaises où l'utilisateur affine ou corrige
plusieurs fois sa demande. Le contexte maximal passe de 384 à 512 tokens.
Le mélange d'entraînement favorise les nouvelles compositions et le
dialogue, avec rejeu des exemples des cycles précédents. Les trois jeux
de test restent hors entraînement et sélection. On distingue le test
gelé d'origine, le lot externe du Cycle 2 (désormais un test de
régression) et le nouveau lot externe du Cycle 3.

Les diagnostics, autorisations, entrées/sorties, imports et limites de
`@admin` ne changent pas. Les essais de code généré restent réservés au
parseur et au bac VM Linux isolé sans capacités hôtes. Le masque ne
s'applique pas au dialogue. Le test de dialogue vérifie des faits
positifs ainsi que certaines contradictions ; il ne valide pas à lui
seul la fluidité d'une conversation.

## Reproduire sur Linux

Utiliser cette révision et le checkpoint Cycle 2
`shion-cycle2-cpu.pt` (voir [son bilan](SHION_CYCLE2_RESULTATS.md)).
Installer les dépendances facultatives de
[Shion](ENTRAINEMENT_SHION.md).

```bash
python -m shion_native.cycle3 --init /chemin/shion-cycle2-cpu.pt --out shion-runs/cycle3 --steps 1000 --interval 200 --threads 8
python -m shion_native.cycle3 --evaluate /chemin/shion-cycle2-cpu.pt --focus --threads 4
python -m shion_native.cycle3 --evaluate shion-runs/cycle3/best.pt --threads 4
```

La sélection de checkpoint n'utilise que la validation. En génération,
il n'y a pas de correction de la réponse, de connaissance du résultat
attendu, ni de nouvelle tentative après l'échec. Les sorties et
constructions requises sont vérifiées sur les cas prévus, sans garantie
d'équivalence sur toute entrée possible.
