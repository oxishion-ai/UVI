<img src="assets/uvi_logo.svg" width="72" height="72" alt="Logo UVI : trois arcs orbitaux bleu, cyan et violet autour d'un noyau central">

# UVI — atelier de programmation avec assistant IA intégré

UVI est un langage de script (lexer, parser, compilateur bytecode, machine
virtuelle et interpréteur tree-walker) livré avec son propre IDE (éditeur,
console, débogueur, canevas de dessin) et un assistant IA intégré,
**Shion**, exécuté localement et sans dépendance lourde.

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
pip install numpy          # seule dépendance non-stdlib, pour Shion
python uvi_core.py
```

`SHION.ASK "question" -> reponse` fonctionne dès le premier lancement,
sans serveur à configurer : Shion tourne en process, dans l'IDE lui-même
(voir `docs/SHION_ARCHITECTURE.md` §8 pour les autres paliers de
déploiement — serveur partagé, matériel obsolète).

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
| `uvi_core.py` | Le langage UVI (lexer/parser/VM/interpréteur), l'IDE Tkinter, les clients IA (Shion) |
| `shion/` | Moteur d'IA Shion : quantification, chargement mémoire paresseux, attention par fenêtre glissante, entraînement, serveur HTTP — voir `docs/SHION_ARCHITECTURE.md` |
| `assets/` | Identité visuelle UVI (logo/icônes) et le script qui les génère |
| `docs/SHION_ARCHITECTURE.md` | Architecture complète de Shion (topologie, algorithme mémoire, plan de déploiement) |
| `server/` | Serveur de conversation locale llama.cpp et test de connexion |
| `UVI_Storage/` | Système de fichiers virtuel persistant de l'IDE (scripts, bibliothèque standard `.uvi`) |
| `uvi_auth.py` | Connexion Google (Supabase Auth) et niveau d'abonnement de l'app de bureau — voir `docs/COMPTES_ABONNEMENTS.md` |
| `supabase/` | Schéma de la base de données (comptes, abonnements) et fonction webhook Stripe |
| `web/site/` | Site vitrine UVI (statique, à déployer sur Netlify — voir `docs/DEPLOIEMENT_NETLIFY.md`) |
| `packaging/` | Empaquetage Windows (PyInstaller + Inno Setup) — voir `docs/EMPAQUETAGE_WINDOWS.md` |

## Shion dans l’IDE

[Configurer la conversation locale](docs/SERVEUR_LOCAL_CPU.md). Shion
combine un modèle de conversation Qwen préentraîné, le parseur UVI et
un petit [réseau de sélection de mémo](shion/UVI_INTENT.md) entraîné
sur des requêtes UVI en français. L’analyse du code n’exécute pas le
programme et peut fonctionner sans serveur de conversation.

## Documentation

- `docs/SHION_ARCHITECTURE.md` — architecture de Shion, de bout en bout.
- `docs/SERVEUR_LOCAL_CPU.md` — installation et lancement du modèle local sur CPU.
- `docs/DEPLOIEMENT_NETLIFY.md` — déployer le site vitrine sur Netlify depuis le dépôt privé.
- `docs/COMPTES_ABONNEMENTS.md` — comptes utilisateurs, connexion Google, abonnements UVI Pro/Plus (Supabase + Stripe).
- `docs/EMPAQUETAGE_WINDOWS.md` — empaqueter UVI en logiciel Windows téléchargeable (PyInstaller + Inno Setup).
