# Shion : protocole du Cycle 4

Le Cycle 4 poursuit le modèle natif du Cycle 3 sans poids ni service tiers.
Le checkpoint précédent est vérifié par empreinte avant d'être chargé.
Le résultat reste expérimental et **désactivé par défaut**.

## Une étape intermédiaire pour le code

Au lieu de produire uniquement des lignes UVI, le modèle apprend aussi
un plan textuel à instructions explicites. Un compilateur déterministe
vérifie la structure de ce plan et le traduit en UVI. Il ne choisit pas
les calculs : ceux-ci restent proposés par le réseau. Un plan hors du
sous-ensemble, incomplet ou dont l'AST n'est pas admissible est refusé,
sans deuxième essai. Exemple fictif :

```text
SET solde 3
REP 2
SET solde solde + 14
END
OUT solde
```

L'oracle compare le résultat du programme avec les sorties attendues dans
la VM Linux isolée et vérifie les constructions demandées. Le langage de
plan n'ouvre ni port ni fichier, n'accorde aucun droit à `@admin` et
n'appelle aucune IA. L'évaluation compare la génération avec plan et la
sortie UVI directe du même checkpoint, sur les jeux annoncés.

## Dialogue avec preuves locales

Le modèle peut recevoir des faits sélectionnés dans la documentation UVI
versionnée ou des diagnostics et traces d'un extrait UVI explicite de la
demande courante. L'exécution éventuelle est confinée au bac VM existant,
sans capacités de l'hôte. Les extraits anciens ou ambigus ne deviennent
pas des résultats de la demande courante. Une preuve n'est pas une réponse ;
le réseau peut ne pas s'en servir correctement. Le lot externe est
évalué aussi sans ces éléments.

## Reproduire sur Linux

Utiliser la version du dépôt de ce cycle et le checkpoint natif du Cycle 3
(voir [ses résultats](SHION_CYCLE3_RESULTATS.md)). Installer les dépendances
facultatives selon [le guide](ENTRAINEMENT_SHION.md).

```bash
python -m shion_native.cycle4 --init /chemin/shion-cycle3-cpu.pt --out shion-runs/cycle4 --steps 800 --interval 200 --threads 8
python -m shion_native.cycle4 --evaluate /chemin/shion-cycle3-cpu.pt --focus --threads 4
python -m shion_native.cycle4 --evaluate shion-runs/cycle4/best.pt --threads 4
```

Les jeux de test des trois cycles précédents sont conservés comme
régressions. Le lot du Cycle 4 est écrit séparément ; il ne participe ni à
l'entraînement ni au choix du checkpoint. On ne déduit pas de validité
générale d'un seul test de sortie, ni de fluidité humaine d'une mesure par
mots attendus.
