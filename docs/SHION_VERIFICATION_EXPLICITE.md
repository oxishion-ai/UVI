# Prototype de vérification explicite d'une sélection UVI

Le module `shion_gpu.verify_selected` n'est pas branché à l'éditeur ni au
modèle et ne change aucun réglage. Il propose un contrat pour une future action
« Vérifier ce script », déclenchée par l'utilisateur sur le tampon sélectionné.
Il ne s'agit pas d'une capacité d'exécution automatique pour le modèle.

- `verify_selected([texte_uvi])` renvoie un statut, des affichages bornés et, en
  cas d'erreur, un code et les coordonnées fournies par le parseur.
- Zéro ou plusieurs sélections donnent un refus. Le parseur et l'allowlist
  existante refusent la syntaxe ou les capacités hors périmètre **avant**
  l'appel à la VM. L'exécution isolée n'accède pas au VFS ni aux E/S de l'éditeur.
- `render(résultat)` produit une réponse fixe, sans modèle. Afficher la sortie
  comme **texte littéral**, pas comme balisage ou instructions.
- L'isolateur existant est testé ici sur Linux. Si indisponible, le contrat
  renvoie explicitement `unavailable`. Cela ne valide pas Android ni un APK.
  Il n'y a pas de repli vers une exécution dans l'éditeur.

Sur 12 questions distinctes, ajouter des faits calculés au prompt a donné
6/12 → 8/12 réponses factuellement correctes, mais le score combiné est resté
à 5/12 avec les exigences de format et de concision. La commande explicite
sépare ce problème de reformulation du résultat de la VM ; elle ne prétend
pas améliorer la conversation générale.
