# Candidat de diagnostic DEF + WHILE : verrou de signature finale

Branche isolée, issue de la préparation et du prévol validés. Elle ne contient
aucun lot privé, oracle, réponse brute, poids ni autorisation de lancement.
La branche de prévol garde son verrou dur ; ce candidat remplace ce verrou
par une garde d'autorisation explicite, **fermée par défaut**.

L'opérateur ne crée le document d'autorisation local qu'après réception du
GO final explicite du propriétaire sur les cinq valeurs exactes (hashes
runner, lot, serveur, modèle et SHA du checkout) et le run ID unique. Le
document est la transcription locale de cette autorisation, non une
signature cryptographique. L'autorisation précédente n'est pas compatible.
Le schéma exige le nouveau but `def_while_observation_real_v1`, un
identifiant de run appartenant à la namespace `obs-real-`, les trois GO
booléens strictement vrais, les cinq identités exactes, 8 requêtes maximum
et 0 relance. Aucun exemple d'autorisation positive n'est livré.

Le runner refuse le document absent, invalide ou ambigu avant accès au
lot ou aux actifs. Il vérifie ensuite sa propre empreinte, le checkout
propre et sa filiation, l'empreinte et le schéma du nouveau lot, puis
celles des deux actifs. Un reçu local de consommation est créé
exclusivement avant la création du mailbox et tout lancement du serveur.
Même identifiant + même répertoire d'autorisation = refus de réutilisation.
Ce reçu ne subsiste pas nécessairement à un redémarrage cloud : l'opérateur
doit vérifier les sauvegardes privées persistantes du run avant tout
lancement, et une autorisation consommée ne permet jamais de reprendre ou
relancer un run. L'ACK externe du prévol précède le démarrage du serveur ;
chaque requête a ses ACK avant/après, aucune relance automatique.
Les délais 180 / 300 / 90 s et le plafond 45 min sont maintenus.

Tests publics : signatures fictives en mémoire, refus des cinq identités
erronées, ancien schéma, mauvais run, absence/GO manquant, limites,
consommation locale exclusive et simulation de huit requêtes en mémoire
avec refus des ACK. Aucun appel de modèle, aucun document d'autorisation
réelle, aucun partage des données du lot. Les tests de la syntaxe et
du transport de la préparation sont conservés.
