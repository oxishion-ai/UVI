# Feuille de route vers un UVI stable

Le but n’est pas d’ajouter des commandes à tout prix : deux moteurs
doivent se comporter de façon prévisible sur le même programme, et un
nouvel hôte doit pouvoir les intégrer sans copier l’IDE.

## Ordre des prochains lots

1. **Qualité et parité.** Le [contrôle](QUALITE_UVI.md) garde visibles
   les trois écarts de limites encore ouverts. Le diagnostic de division
   par zéro est aligné ; introduire une configuration commune des limites.
   Conserver les comportements historiques derrière un profil explicite
   si l’harmonisation change un contrat public.
2. **Compilateur UVI écrit en UVI.** B1 couvre DEF/CALL ; B2 ajoute
   les expressions composées avec priorités et court-circuit. Maintenir
   le point fixe C2 = C3 et un corpus indépendant comparé à C0. B3
   ajoute MODULE/EXPORT et les inclusions IMPORT via le VFS,
   sans confondre module isolé et inclusion dans la portée. B4 compile
   @admin sans accorder de droit, en excluant les dépendances VFS.
   Conserver ce cloisonnement lorsque le sous-ensemble s’élargit.
3. **Diagnostics et syntaxe.** Partager un diagnostic structuré avec
   code stable, fichier, ligne, colonne et, quand connu, intervalle.
   Partir des erreurs d’indentation et des fins de bloc avant d’unifier
   les erreurs d’expression. Garder @SYNTAX INDENT facultatif tant
   que le formateur/migrateur et les éditeurs ne passent pas le corpus
   existant. Un changement de défaut relève d’une version majeure.
4. **Contrat hôte et bibliothèque standard.** Séparer console/saisie,
   VFS, interruption et autorisations des outils propres à l’IDE.
   Tester le contrat avec un hôte headless, desktop et mobile. Bâtir
   std sur les structures et chaînes déterministes, puis des E/S
   portables injectées par l’hôte et des erreurs documentées. Pas de
   dépendance Tkinter/Kivy dans le moteur ni d’accès au système par
   défaut dans la bibliothèque.
5. **Mémoire et vitesse.** Mesurer avant de modifier la représentation.
   Comparer les slots contigus aux dictionnaires de frames sur appels,
   boucles et tableaux, débogueur compris. Ne spécialiser des valeurs
   que si les tests préservent portée, erreurs et limites. Traiter
   séparément les garanties @admin : mémoire bornée, durée de vie,
   autorisation ponctuelle, pas d’adresse ni d’appel système natif.

La [RFC de départ](RFC_UVI_INDENT_MEM_BOOTSTRAP.md) et le
[bootstrap B4](../bootstrap/README.md) décrivent ce qui est déjà livré.
