# Conversation Shion sur CPU

La conversation utilise uniquement un checkpoint du modèle natif Shion.
Aucun modèle ni service tiers n'est téléchargé ou utilisé. L'analyse
statique par le parseur UVI et les transformations conservatrices restent disponibles
dans l'IDE même en l'absence de poids conversationnels.

## Lancer le service

1. Installer les dépendances facultatives dans un environnement Python séparé :

   ```bash
   python -m pip install -r requirements-shion.txt
   ```

   PyTorch est une bibliothèque de calcul, non un modèle préentraîné.
2. Entraîner un checkpoint Shion avec le pipeline `shion_native`. Le serveur
   ne télécharge aucun poids et échoue au démarrage si le checkpoint manque.
   Réserver `shion-checkpoints/shion.pt` à un checkpoint évalué et sélectionné
   pour l'usage courant. Pour essayer délibérément un checkpoint expérimental :

   ```bash
   python -m server.serve_shion --checkpoint /chemin/vers/le-pilote.pt --allow-experimental
   ```

   Ne charger que des checkpoints de confiance, produits par le pipeline
   propre à Shion. Une perte de validation basse n'établit ni la justesse
   des réponses ni une qualité conversationnelle générale.
3. Dans les réglages de l'IDE, utiliser `http://127.0.0.1:8000` et
   `shion-local`, puis **Tester la connexion**. En version source, **Démarrer
   Shion** utilise le checkpoint local configuré (`SHION_CHECKPOINT`, ou
   chemin par défaut). En version Windows empaquetée, démarrer séparément
   le service depuis Python, puis se connecter dans l'IDE. Le fichier de clé
   locale doit être le même côté client et serveur, par exemple via
   `SHION_LOCAL_KEY_FILE`. Ce secret n'est ni versionné ni transmis hors
   de la boucle locale.

## Vérification et périmètre

```bash
python server/smoke_test.py
```

Le serveur n'écoute que sur `127.0.0.1`, exige une clé locale sur chaque
route, n'accepte pas les requêtes de navigateur et ne contacte pas de
service distant. Le client ne suit pas les redirections. Le modèle ne peut
pas appeler d'outils. L'IDE analyse le texte source sans exécuter le
programme de l'éditeur avec ses capacités réelles. Un bref essai VM est
possible sous Linux, dans un sous-processus borné en temps et en mémoire,
sur les propositions dont l'AST respecte une liste stricte de
constructions sans capacités : il ne peut pas importer de module, lire
de port, accéder au VFS du projet ou utiliser `@admin`. L'essai rapporte
des observations, pas une preuve que l'intention a été respectée. Une
optimisation neuronale n'est montrée que si l'essai confirme les mêmes
sorties et variables finales avec moins de pas VM. Aucun changement
n'est appliqué automatiquement. Si le texte généré annonce une sortie que la VM
isolée contredit, l'IDE retire cette explication et montre la trace observée.
Sur Windows, macOS et Android, l'absence de bac isolé laisse la vérification
limitée à la syntaxe. Le serveur CPU limite PyTorch à quatre threads par défaut (ou moins si le processeur en a moins), réglable par
`--threads`.

Les règles de `@admin`, du VFS et des ports `IO.*` ne changent pas.
L'APK Android n'embarque pas PyTorch ni de checkpoint, et ne bascule
vers aucun autre modèle. La version Web n'offre pas de conversation
tant qu'un déploiement natif dédié n'est pas prêt.
