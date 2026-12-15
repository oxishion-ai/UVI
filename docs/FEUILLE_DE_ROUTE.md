# Feuille de route vers un UVI stable

Le but n’est pas d’ajouter des commandes à tout prix : deux moteurs
doivent se comporter de façon prévisible sur le même programme, et un
nouvel hôte doit pouvoir les intégrer sans copier l’IDE.

## Ordre des prochains lots

1. **Qualité et parité.** Le [contrôle](QUALITE_UVI.md) n’a plus
   d’échec attendu recensé. Le diagnostic de division par zéro et les
   trois limites de ressources partagent désormais un contrat. Maintenir
   les tests aux seuils et un profil explicite pour les hôtes qui
   utilisaient les anciens plafonds autonomes.
2. **Compilateur UVI écrit en UVI.** B1 couvre DEF/CALL ; B2 ajoute
   les expressions composées avec priorités et court-circuit. Maintenir
   le point fixe C2 = C3 et un corpus indépendant comparé à C0. B3
   ajoute MODULE/EXPORT et les inclusions IMPORT via le VFS,
   sans confondre module isolé et inclusion dans la portée. B4 compile
   @admin sans accorder de droit, en excluant les dépendances VFS.
   Conserver ce cloisonnement lorsque le sous-ensemble s’élargit.
3. **Diagnostics et syntaxe.** Le parseur Python et B6 partagent
   les [diagnostics de disposition et d’expression courants](DIAGNOSTICS_UVI.md),
   avec code stable, fichier, ligne, colonne et intervalle quand il est connu.
   Le [migrateur](MIGRATION_INDENT.md) vérifie la conservation de l’AST ;
   le corpus couvre les exemples du dépôt et le chemin de préparation
   des éditeurs sans interface graphique. Garder @SYNTAX INDENT
   facultatif : tester les parcours dans les éditeurs et des scripts
   utilisateurs avant toute proposition de changement de défaut,
   réservée à une version majeure.
4. **Contrat hôte et bibliothèque standard.** Le [contrat V1](CONTRAT_HOTE.md)
   sépare console/saisie, VFS, interruption et autorisations de l’éditeur ;
   bureau et mobile partagent l’adaptateur VM. Les premiers [modules
   standard](BIBLIOTHEQUE_STANDARD.md) couvrent les chaînes et tableaux
   déterministes. Les [ports texte](PORTS_TEXTE.md) injectent les E/S
   portables avec des droits indépendants et des diagnostics stables.
   Pas de dépendance Tkinter/Kivy dans le
   moteur ni d’accès au système par défaut dans la bibliothèque.
5. **Mémoire et vitesse.** Un [banc de frames](PERF_VM_FRAMES.md) compare
   les dictionnaires, les métadonnées fixes et les compteurs denses sur
   appels, boucles et tableaux, débogueur compris. Seules les métadonnées
   fixes des frames ont été adoptées ; les dictionnaires UVI restent
   inchangés. Ne spécialiser des valeurs que si les tests préservent
   portée, erreurs et limites. Traiter
   séparément les garanties @admin : mémoire bornée, durée de vie,
   autorisation ponctuelle, pas d’adresse ni d’appel système natif.

La [RFC de départ](RFC_UVI_INDENT_MEM_BOOTSTRAP.md) et le
[bootstrap B6](../bootstrap/README.md) décrivent ce qui est déjà livré.
