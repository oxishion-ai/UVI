# Runner DEF + WHILE — proposition NON EXECUTÉE

Base isolée du transport : 21903db9de512bc46f8ce196533246242684894c.
Base moteur figée : f9a1308469e6fb842089c669540a1f3154c4187b.

**Statut : revue du code seulement.** Aucun appel au modèle, aucun exercice
exécuté, aucune compilation du runner, aucun score. Aucune fusion.
Le fichier de lot, ses prompts et ses oracles sont remis séparément au
propriétaire et ne sont pas inclus dans le dépôt. Le nouveau lot de
développement ne doit jamais servir à l'entraînement.

## Contrat et critères de la proposition

Quatre exercices distincts, deux bras appariés par exercice : rappel syntaxique
commun, ou même rappel plus contrôle générique d'invariant. Ordre alterné
A/B, B/A, A/B, B/A. Huit requêtes maximum, aucune reprise, aucune réparation.
L'oracle et les probes de contrôle hors exemples ne sont jamais transmis au modèle.

Référence locale externe Qwen2.5-Coder-7B-Instruct GGUF Q4_K_M identifiée
par SHA-256 ; CPU, 4 threads, 1 slot, 2048 tokens de contexte, 192 tokens
de sortie, greedy (température 0, top_p 1, top_k 1), seed 1234.
Le serveur est local seulement, hors ligne, GPU 0, sans téléchargement,
sans API externe ni intégration dans Shion.

Avant toute activation : deux approbations explicites du propriétaire pour
les fichiers exacts runner/lot, et autorisation explicite de la génération
réelle ; fichier d'approbation séparé avec les empreintes exactes du runner,
du lot, du serveur, du modèle et du commit. Le code doit être dans le
checkout Git figé et propre. Pas de fichier d'approbation livré.
Prévol sauvegardé et confirmé avant démarrage du serveur ; intention
avant chaque requête, résultat après chaque requête, bilan final.
Via le superviseur existant : 180 s par requête, 300 s d'attente
de l'instantané, 90 s pour l'accusé ; comparaison indépendante de la
copie et SHA-256. Délai mural de diagnostic 45 minutes, pas de relance.
ACK absent, mauvais contenu ou échec de sauvegarde : arrêt avant
l'appel suivant. Les données de sauvegarde sont privées, pas de publication
de prompts, sorties brutes, réponses attendues, poids ou identifiants.

Le script brut n'est jamais réparé. Le parseur réel distingue le format
du parse ; un sous-ensemble AST restrictif exige la DEF et signature exactes,
un WHILE direct, un retour, deux CALL/affichages directs et les arguments
dans l'ordre. Exécution du candidat intact par tree-walker et VM dans un
processus borné, puis probes distinctes avec le texte original de la DEF
inchangé. Les limites sont distinguées du score : format, syntaxe, structure,
traps et premier désaccord de sortie, fidélité comportementale de
développement et paires complètes. Sans preuve dynamique d'un tour WHILE,
l'emploi effectif reste **non vérifiable** ; aucune conformité complète
n'est certifiée par simple présence de la boucle ni par une sortie correcte.

## Avant lancement : points à confirmer

1. Rejeu CPU du transport séparé par Piko et revue statique des deux livrables.
2. Approbation explicite du propriétaire du runner ET du lot (empreintes).
3. Revue des fixtures nouvelles, tests unitaires/à blanc si autorisés, puis
   prévol stockage et identité locale du serveur/7B. Aucun de ces tests
   n'a été exécuté pendant la préparation de ce document.
4. Si correction du runner/lot nécessaire, nouvelle empreinte et nouvelle
   confirmation avant génération. Maintenir main, v7-dev et Shion intacts.
