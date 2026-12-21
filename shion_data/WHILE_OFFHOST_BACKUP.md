# Sauvegarde hors du volume de calcul (diagnostic CPU WHILE)

Ce protocole n'autorise aucun nouveau lot et ne reprend pas une session
interrompue. Le banc figé reste fermé. Le chemin réel du lanceur exige le
superviseur : en l'absence de réponse vérifiée, il ne charge ni n'appelle
le modèle au prévol, ou s'arrête avant la requête suivante pendant le lot.

- Préparer **un dossier privé dédié de la Bibliothèque**, vérifier son
  audience, puis utiliser une lecture distincte pour vérifier que le
  test synthétique se conserve dans ce dossier. Le stockage doit être
  indépendant du volume d'exécution. Aucun dépôt GitHub public.
- Fournir au lanceur `--backup-mailbox <dossier-local-existant>` et
  `--backup-run-id <id-court-unique>` avec 8 à 64 caractères
  alphanumériques minuscules/tirets. Le lanceur réserve ce sous-dossier
  en exclusif (0700). Garder ouverts le superviseur de confiance et le
  processus surveillé. Aucun secret n'est passé au lanceur.
- Le modèle peut prendre **180 s** par requête. Le superviseur dans
  `library-supervisor.js` attend **300 s** l'apparition de l'instantané
  suivant (distinct des **90 s** dont le lanceur dispose pour recevoir
  l'ACK après publication). Il refuse un délai de surveillance inférieur
  ou égal au timeout de génération épinglé par le prévol.
- Le superviseur attend les fichiers immuables `WHILE-<id>-NNN.json`
  (ordre strict, début 000), contrôle `run_id` et `sequence`, enregistre
  chaque fichier comme une révision épinglée, récupère cette révision
  dans un répertoire vide distinct et compare les octets. S'il concorde,
  il publie atomiquement et sans écraser un fichier
  `WHILE-<id>-NNN.ack` qui contient uniquement une table JSON
  `{"sha256":"<empreinte des octets>","library_file_id":"<id vérifié>"}`.
  La lecture du fichier de départ à la place du fichier rematérialisé ne
  vaut pas vérification. Pas d'accusé sur écriture ambiguë, délai,
  divergence ou mauvais destinataire ; ne pas réessayer automatiquement.
- Une confirmation au prévol précède l'activation du serveur. Un état
  d'intention est conservé avant chaque requête, puis un état de résultat
  avant de passer à la suivante ; un fichier final est confirmé de même.
  Une génération est potentiellement partie dans le court intervalle
  entre l'accusé précédent et l'accusé du résultat. Un arrêt exactement
  pendant cet intervalle ne laisse pas un résultat confirmé. Il ne faut
  ni déduire un score nul ni relancer automatiquement. Les révisions
  déjà confirmées restent exploitables en cas de perte du volume.
- Le rapport conserve les compteurs, empreintes et diagnostics autorisés
  du lanceur ; il ne rend ni les réponses brutes, ni les prompts, ni les
  secrets, ni les poids, ni les exercices/corrigés du banc figé. Cette
  restriction protège le matériel d'évaluation mais ne permet pas de
  reconstruire les programmes originaux.

### Paramètres du superviseur

Appeler `superviseWhile({runId, workspaceRoot, folderId, base,
expectedFakeBackend})` dans le contexte des outils autorisés. Le dossier
local de transit du lanceur est `<workspaceRoot>/<base>/mailbox`. Les
deux côtés utilisent le même identifiant de session. Le dossier Library
doit avoir été vérifié propriétaire et non partagé avant lancement.
Le superviseur vérifie les quatre identités du prévol et leur invariance,
ne confirme que la révision relue, et s'arrête sur le rapport final
vérifié (50 instantanés au maximum pour 24 cas appariés).
