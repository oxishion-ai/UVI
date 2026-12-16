<img src="assets/uvi_logo.svg" width="72" height="72" alt="Logo UVI : trois arcs orbitaux bleu, cyan et violet autour d'un noyau central">

# UVI — atelier de programmation avec assistant IA intégré

UVI est un langage de script (lexer, parser, compilateur bytecode, machine
virtuelle et interpréteur tree-walker) livré avec son propre IDE (éditeur,
console, débogueur, canevas de dessin) et un assistant IA intégré,
**Shion**, exécuté localement et indépendant de tout autre modèle.

## Identité visuelle

Le « noyau » UVI : trois arcs orbitaux — bleu, cyan, violet — autour d'un
point central, pour les trois mots du nom (**U**nivers · **V**ision ·
**I**ntelligence). Généré par [`assets/generer_logo.py`](assets/generer_logo.py)
sans aucune dépendance d'image (ni Pillow, ni bibliothèque externe — juste
`tkinter.PhotoImage` pour les PNG et du XML écrit à la main pour le SVG),
dans l'esprit « zéro framework » du reste du projet. Le même dessin sert
trois fois : le badge de la barre du haut de l'IDE (`dessiner_noyau_uvi`
dans `uvi_core.py`), l'icône de fenêtre (barre des tâches / alt-tab), et
ce SVG pour la documentation.

## Démarrage rapide

```bash
python uvi_core.py
```

`SHION.ASK "question" -> reponse` attend un serveur Shion natif démarré
localement avec un checkpoint compatible. Suivre [le guide du serveur](docs/SERVEUR_LOCAL_CPU.md)
ou [le guide d’entraînement](docs/ENTRAINEMENT_SHION.md). Sans serveur,
le langage et l’analyse statique dans l’IDE restent utilisables.
Le modèle de conversation (PyTorch et poids) est facultatif.

## Syntaxe indentée

Un fichier qui commence par `@UVI` utilise les blocs de quatre espaces
sous les en-têtes finissant par `->`. L’instruction juste après l’en-tête
est à la ligne logique 1. `@SYNTAX INDENT` reste accepté en deuxième ligne.
Pour exécuter un ancien fichier sans le convertir, ajouter explicitement
`@SYNTAX LEGACY` après `@UVI` ; pour créer une copie en syntaxe actuelle,
utiliser le [migrateur](docs/MIGRATION_INDENT.md). Voir le
[script d’exemple](docs/examples/indent.uvi).

Le [mode @admin](docs/ADMIN_MEMORY_V1.md) ajoute des tampons VM bornés, sur autorisation ponctuelle de l’hôte.
Le [bootstrap UVI](bootstrap/README.md) compile son propre source dans la VM UVI.
La [bibliothèque standard](docs/BIBLIOTHEQUE_STANDARD.md) fournit `std:math`, `std:text` et `std:array`.
Les [ports texte](docs/PORTS_TEXTE.md) ajoutent des entrées/sorties accordées par l’hôte.
Voir aussi le [contrôle de qualité](docs/QUALITE_UVI.md) et la [feuille de route](docs/FEUILLE_DE_ROUTE.md).
Le [bilan UVI.7](docs/CLOTURE_UVI7.md) regroupe les commandes et la checklist Android.

## Structure du dépôt

| Dossier / fichier | Contenu |
|---|---|
| `uvi_engine.py` | Lexer, parseur, interpréteur et VM UVI, indépendants de l’interface |
| `uvi_core.py` | IDE de bureau Tkinter et intégration de Shion |
| `shion/assistant.py` | Client local et analyse statique des scripts ; les autres prototypes de `shion/` sont historiques |
| `shion_native/` | Corpus, entraînement et évaluation du modèle natif Shion |
| `assets/` | Identité visuelle UVI (logo/icônes) et le script qui les génère |
| `docs/ENTRAINEMENT_SHION.md` | Architecture et procédure du pipeline natif Shion |
| `server/` | Serveur de conversation Shion natif en boucle locale et test de connexion |
| `UVI_Storage/` | Système de fichiers virtuel persistant de l'IDE (scripts, bibliothèque standard `.uvi`) |
| `uvi_auth.py` | Connexion Google (Supabase Auth) et niveau d'abonnement de l'app de bureau — voir `docs/COMPTES_ABONNEMENTS.md` |
| `supabase/` | Schéma de la base de données (comptes, abonnements) et fonction webhook Stripe |
| `web/site/` | Site vitrine UVI (statique, à déployer sur Netlify — voir `docs/DEPLOIEMENT_NETLIFY.md`) |
| `packaging/` | Empaquetage Windows (PyInstaller + Inno Setup) — voir `docs/EMPAQUETAGE_WINDOWS.md` |

## Shion dans l’IDE

[Configurer la conversation locale](docs/SERVEUR_LOCAL_CPU.md). Shion
utilise un modèle natif entraîné à partir de poids aléatoires, sans téléchargement
de poids tiers. Le parseur UVI vérifie le code source et les propositions ;
l’analyse statique n’exécute pas le programme et reste disponible sans
serveur. Le pipeline d’entraînement et ses mesures font partie de
`shion_native/`. Les premiers checkpoints sont expérimentaux.

## Documentation

- `docs/ENTRAINEMENT_SHION.md` — architecture, entraînement et résultats de Shion.
- `docs/SHION_CYCLE2.md` — protocole de continuation et tests gelés du Cycle 2.
- `docs/SHION_CYCLE3.md` — génération avec retrait structuré et évaluation du Cycle 3.
- `docs/SHION_CYCLE4.md` — plans compilables et dialogue avec preuves locales.
- `docs/SHION_ARCHITECTURE.md` — archive de l’ancien prototype NumPy.
- `docs/SERVEUR_LOCAL_CPU.md` — installation et lancement du modèle local sur CPU.
- `docs/DEPLOIEMENT_NETLIFY.md` — déployer le site vitrine sur Netlify depuis le dépôt privé.
- `docs/COMPTES_ABONNEMENTS.md` — comptes utilisateurs, connexion Google, abonnements UVI Pro/Plus (Supabase + Stripe).
- `docs/EMPAQUETAGE_WINDOWS.md` — empaqueter UVI en logiciel Windows téléchargeable (PyInstaller + Inno Setup).
