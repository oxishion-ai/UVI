# @admin V1 : tampons d’octets bornés

Ouvre l’[exemple](examples/admin-memory.uvi) et clique sur **VM**. La fenêtre
d’autorisation concerne uniquement ce lancement ; fermer la boîte équivaut
à refuser. Sans autorisation, le programme doté d’un bloc @admin ne démarre pas.
Le tree-walker affiche que le bloc nécessite la VM. Un module chargé par un
script ou un lancement Shion n’hérite pas du droit.

## Syntaxe

    @UVI
    @SYNTAX INDENT
    @admin ->
        MEM.ALLOC 4 -> tampon
        MEM.WRITE_U8 tampon -> 0 -> 42
        MEM.READ_U8 tampon -> 0 -> valeur
    ! valeur

- MEM.ALLOC taille -> nom : taille entière strictement positive, octets mis
  à zéro. Un nom ne peut être déclaré qu’une fois dans le bloc actif.
- MEM.READ_U8 nom -> offset -> résultat : range l’octet lu dans une
  variable UVI. Les indices entiers vont de zéro à taille moins un.
- MEM.WRITE_U8 nom -> offset -> octet : stocke un entier entre 0 et 255.
  Pas de conversion implicite des nombres réels ni des booléens.

Les noms de tampon vivent dans un espace distinct des variables UVI.
Ils ne permettent ni de récupérer une adresse, ni d’exporter un handle.
Les octets lus sont des entiers ordinaires que l’on peut garder à la
sortie. La région est libérée en sortie normale, sur @STOP, erreur,
dépassement du budget de pas ou pause de débogage. Cette version ne
change pas le comportement du bouton d’arrêt des scripts VM ordinaires.

Le budget par défaut est **64 Kio alloués au total par exécution** :
quitter un bloc libère ses octets mais ne recharge pas le quota. Il y a
au plus 128 tampons simultanés par bloc. Si l’hôte fixe le budget par
l’API, le plafond est de 1 Mio. Il n’existe aucune adresse de processus,
aucun pointeur natif, accès système, fichier ou réseau supplémentaire.

V1 accepte les affectations simples, les conditions, les boucles,
l’affichage et @STOP dans le bloc. Elle refuse les appels utilisateur,
les définitions, les imports et les blocs @admin imbriqués. Un bloc
@admin peut être placé au niveau du script ou dans un bloc de contrôle
du script, pas au sein d’une fonction ou d’une routine.

## Intégration de l’hôte

L’IDE desktop et l’hôte mobile demandent une décision pour le script
chargé avant de démarrer la VM. Le moteur ne charge ni Tkinter ni
Kivy. Pour une intégration headless de confiance, l’hôte peut construire
UVIVirtualMachine(admin_memory_authorized=True) après avoir obtenu sa
propre autorisation explicite. Le droit est consommé par l’appel à run ;
il n’est ni sérialisé ni réutilisé. Il n’y a pas de mode permanent.

L’en-tête VM requires_admin_memory signale une extension facultative
du bytecode JSON existant. Les limites des régions et les cibles de
contrôle sont vérifiées avant exécution. Le marquage seul ne vaut jamais
autorisation. Sans extension, le format et les opcodes existants restent
inchangés ; les anciens moteurs ne reconnaissent pas les nouveaux opcodes.

Le [bootstrap UVI-B4](../bootstrap/README.md#tampons-bornés-admin)
émet le même type de bytecode sans accorder cette autorisation. Dans ce
sous-ensemble, le bloc doit être déclaré dans la source principale :
ni les modules ni les sources incluses via le VFS n’introduisent de
région `@admin`.

## Mesures

    git worktree add --detach /tmp/uvi-vm-base 0409f48
    python benchmarks/bench_vm.py --baseline /tmp/uvi-vm-base --runs 31 --include-admin

Les mesures historiques sont comparées à la branche VM publiée. Le cas
@admin exécute 2 000 écritures et 2 000 lectures dans un tampon de
256 octets et se mesure uniquement sur le candidat.

Sur le banc CPython 3.12.16 (x86_64), 31 paires : écarts médians appariés
de −0,52 % à +0,40 % pour les scripts ordinaires, à pic tracé identique.
Le cas @admin exécute 32 022 instructions ; 5,84 ms sans le débogueur,
7,78 ms avec, et 2 558 à 2 646 octets de pic d’allocations Python observé.
Ce ne sont pas des mesures de RAM totale ni des mesures sur téléphone.
