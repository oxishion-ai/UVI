# Shion : conversation locale sur CPU

La conversation de l’IDE utilise Qwen2.5-1.5B-Instruct, un modèle
préentraîné distinct du petit réseau UVI entraîné dans le dépôt. Le
parseur UVI examine le script, sans l’exécuter ni ouvrir ses imports.
Le petit réseau sélectionne un mémo de domaine lorsqu’il est assez
confiant. Les suggestions du modèle ne sont jamais exécutées. Le bouton **Optimiser**
privilégie une analyse statique : il peut signaler une affectation entière
invariante dans une boucle simple, et s’abstient hors de ce cas vérifiable.

## Démarrer sur PC

1. Installer un binaire `llama-server` de
   [llama.cpp](https://github.com/ggml-org/llama.cpp) dans le PATH, ou
   renseigner `SHION_LLAMA_SERVER` avec son chemin absolu.
2. Télécharger les [poids GGUF officiels de Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
   (1,12 Go, téléchargement explicite et SHA-256 vérifié) :

       python server/serve_llamacpp.py --download

3. Dans les paramètres de l’IDE, cliquer sur **Démarrer Shion**, ou
   démarrer manuellement avant d’ouvrir l’éditeur :

       python server/serve_llamacpp.py

L’IDE appelle uniquement la boucle locale HTTP, par défaut
`http://127.0.0.1:8000`, avec l’alias `shion-local`. Il ne suit pas les
redirections, n’utilise pas de proxy et ne publie pas les scripts.
Seules les nouvelles variables `SHION_LOCAL_URL`, `SHION_LOCAL_MODEL` et
`SHION_LOCAL_API_KEY` configurent le client par environnement.
`SHION_GGUF_PATH` permet de choisir un fichier GGUF local au démarrage
du serveur. Aucune ancienne configuration de service distant n’est
reprise. Le lanceur crée une clé aléatoire locale non versionnée
que l’IDE lit automatiquement. Retire les anciennes clés et son URL de ton fichier local si elles
n’ont plus d’usage. Aucun poids de conversation n’est livré dans Git.

## Vérification

Depuis la racine du dépôt, serveur en cours :

    python server/smoke_test.py

Teste une conversation à deux tours, puis les boutons d’analyse de
l’éditeur. Sans serveur, l’analyse reste statique et l’interface
l’indique ; la conversation ne bascule pas sur un modèle de
démonstration. La contrôle syntaxique n’est pas une preuve de
correction ni d’amélioration de vitesse. Fais tourner les tests et
mesure les temps avant d’appliquer une suggestion.

L’APK n’embarque pas ces poids. La page Shion Mobile utilise sa propre
conversion ONNX dans le navigateur, sur un appareil WebGPU
compatible ; elle ne fournit pas le parseur Python de l’IDE.
