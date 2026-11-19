# J1 · La balançoire : analyse

19 novembre 2026. Règles de lecture écrites et commitées avant de regarder les chiffres : JOURNAL.md, 18/11,
« analyse de J1 » (R0 à R7, commit 592d6bd). Calculs : `scripts/j1_analyse.py` (mesures, porte, affirmations, optima)
et `scripts/j1_long.py` (oracle, sondes), tous sur le Mac, sans dépense. Tableaux complets :
`reports/j1_analyse/tables.md` ; chiffres bruts : `runs/j1_analyse/summary.json`. Tests des lectures dans les deux
sens : `tests/test_j1.py`.

**Les deux chiffres.** Constats : 13 trouvés. 9 sont fermés ici ; 4 restent ouverts (fin du rapport), dont un seul
demande une décision de Captain.

## En une phrase

La porte de J1 est franchie, mais seulement par les deux LeWM : LeHami ne tient le pendule en haut que dans 2 des
4 000 épisodes qu'il a joués, et la cause est mesurée : au-delà d'une douzaine d'images, ses sensibilités aux couples
n'ont plus de rapport avec la vraie physique.

## Ce qui a été vérifié avant de lire

- 600 conditions rassemblées des 4 cartes (40 par modèle, aucun doublon, aucun échec), comptes de chaque fichier
  identiques à ceux du journal de l'évaluation.
- Les 15 entraînements vont à 35 époques, y compris les 5 de la carte relancée à la main (`metrics.csv`).
- Découpage en paquets de 5 seulement sur les 30 conditions GD budget 4 à H ≥ 42, comme prévu, pour les trois bras.

## Constats

1. **La porte est franchie (R1).** Quatre couples ont une condition à 5 tenus sur 20 ou plus en moyenne sur les
   graines, tous des LeWM : b3f × gradient (16,0 à H = 81, λ = 0 ; 15,0 à λ = 0,1 ; les 5 graines entre 14 et 18),
   b3f × GRASP (7,8 ; 5 graines sur 5 à 5 ou plus), b0s × gradient (6,8 à H = 81, λ = 0,1 ; 4 graines sur 5),
   b0s × CEM de LeHami (6,2 ; 3 graines sur 5). Le maximum sur 8 conditions par couple est optimiste, mais b3f ×
   gradient passe largement à chaque graine. Le passage à J2 reste la décision de Captain (voir les questions).
2. **LeHami ne tient presque rien.** 2 épisodes tenus sur 4 000 (200 conditions × 20), tous deux au budget ¼ du
   gradient à H = 42 ; 0 dans les 160 conditions au budget de base, aux 5 graines, sous les 4 planificateurs, aux 4
   horizons et aux deux poids d'effort. Il lève le pendule environ 1 fois sur 20, au niveau des couples au hasard
   (0,6 levé et 0,1 tenu sur 20, R2).
3. **L'oracle tient 20 sur 20 à 42 et 81 images** sous les 4 planificateurs (R3). À 9 images, 0 partout, comme prévu
   (la levée demande au moins 30 images). À 21 images, l'oracle tient 11 à 18 épisodes, les modèles appris 0 : il leur
   faut au moins 42 images.
4. **Deux façons d'échouer opposées.** Les échecs de LeHami sont surtout « approché » (226 sur 379 sous le gradient) :
   il pompe trop, monte en médiane à 1,46 fois l'énergie du sommet et passe près du haut à 2,4 rad/s (la boîte
   demande moins de 0,5). Les échecs des LeWM sont surtout « immobile » (208 sur 314 pour b0s), énergie médiane 0,04 :
   quand ils échouent, ils ne démarrent pas.
5. **Le gradient domine sur les modèles appris, pas sur l'oracle.** Sur l'oracle, les 4 planificateurs font 20/20 à
   42 et 81. Sur b3f, à H = 81, λ = 0,1 : gradient 15,0, GRASP 7,4, CEM de LeHami 1,4, CEM au même budget 0,2. Plus de
   budget aide le gradient (b3f à H = 81 : 10,4 au budget ¼, 15,0 au budget 1, 17,8 au budget 4) et presque pas le CEM
   (0,2 à 1,6). Lu sans verdict : c'est l'affirmation 4, celle de J2.
6. **Affirmation 1, chiffre de tête (R4) : lisible selon la règle, mais dégénéré.** À H = 81, λ = 0,1, contre b0s :
   D par graine = −4, −5, −3, −2, −4 ; moyenne −3,6, intervalle [−5,0 ; −2,2]. Aucun des mots écrits d'avance ne
   s'applique (« favorable à la mémoire » demandait un intervalle au-dessus de 0). Mais LeHami est à 0 sous les deux
   planificateurs : D se réduit à « b0s gagne plus avec le gradient qu'avec le CEM » et ne dit rien de la mémoire de
   LeHami. À côté : écart sous le gradient seul −6,8 [−9,6 ; −4,0], sous CEM −3,2 [−6,4 ; 0,0] ; contre b3f, D = −14,8
   [−15,8 ; −13,8]. Au niveau « levé », D = −5,8 [−11,4 ; −0,2]. À λ = 0, D = −1,0 [−3,3 ; +1,3]. La rivale « le court
   suffit » ne s'applique pas : tout le monde est à 0 à 9 et 21 images.
7. **Affirmation 2 (R5) : non lisible.** À H = 42, gradient, λ = 0,1, seules 2 graines ont un départ levé à la fois
   par LeHami et par b0s (il en faut 3). Contre b3f (3 graines), l'effort de LeHami vaut 8,1 fois celui de b3f,
   intervalle [1,3 ; 50]. Descriptif, tous départs levés : LeHami 21,5 fois l'optimum en médiane (8 levés), b0s 2,2
   (21), b3f 1,9 (39). La rivale « le planificateur seul » n'est pas lisible non plus (sous CEM, aucun départ commun).
   Les rares levées de LeHami sont des passages au hasard dans la boîte, pas des levées économes.
8. **Les sondes lisent bien les 15 modèles (R6).** Erreur sur les épisodes de validation : angle 0,010 rad pour tous,
   vitesse 0,27 rad/s (LeHami), 0,30 (b0s), 0,14 (b3f), sous les seuils 0,1 et 0,5. Aucun modèle n'est sorti de R6.
9. **Fidélité le long du plan optimal (R6a) : LeHami ne voit pas l'effet de ses couples.** Cosinus médian entre
   l'effet prédit et l'effet vrai d'un couple sur l'état à 42 images : LeHami de −0,10 à +0,03 selon la graine (au
   hasard ; seul le dernier couple, 0,74, garde sa direction), b0s 0,98 à 1,00, b3f 0,99 à 1,00. L'attendu écrit
   d'avance (LeHami bas, LeWM près de 1) est retrouvé aux 5 graines, et la colonne des succès suit : 0 tenu à H = 42
   pour LeHami, 1 à 3 pour b0s, 4 à 12 pour b3f.
10. **Gramien à 81 images (R6b) : celui de LeHami explose.** Rapport de trace modèle / vraie physique, médiane des
    20 départs, plan nul : LeHami 1,6 × 10³ à 3,3 × 10⁶ selon la graine (plan au hasard : 2,8 × 10² à 7,1 × 10⁶),
    b0s 1,3 à 4,5, b3f 1,0 à 1,4. En J0, LeHami valait 0,47 sur un autre jeu : le pendule faible fait diverger ses
    longs déroulés. Un gradient des millions de fois trop grand, et dans une direction au hasard (constat 9) : le
    planificateur ne peut rien en tirer, et le CEM non plus, puisque les déroulés eux-mêmes sont faux (constat 11).
11. **La montée finale (R6c) n'est pas retrouvée : c'est pire.** Selon la règle, elle n'est retrouvée pour aucun
    modèle. Pour LeHami, l'écart d'angle maximal atteint 2,6 à 3,05 rad (presque un demi-tour), mais il passe π/2 en
    médiane entre l'image 19,5 et 33, pas dans les 8 dernières : l'écart vaut déjà 0,46 rad à la 12ᵉ image et grandit
    ensuite pendant toute la montée. En J0, LeHami suivait 34 images avant de rater la fin ; en J1, il décroche tôt.
    Les LeWM ne passent jamais π/2 (écart maximal médian 0,54 à 0,89 rad pour b0s, 0,21 à 0,35 pour b3f, presque tout
    dans les dernières images).
12. **λ change peu.** Les tenus à λ = 0 et à λ = 0,1 restent proches partout (b3f gradient H = 81 : 16,0 et 15,0).
13. **Les deux LeWM diffèrent nettement.** b3f, l'encodeur de 3 images, tient deux fois plus que le jumeau b0s sous
    le gradient (15,0 contre 6,8 à H = 81) : il lit mieux la vitesse (sonde 0,14 contre 0,30 rad/s).

## Ce qui reste ouvert (4)

1. **La décision de J2** (Captain). Le protocole fait de J2 une carte « LeHami moins LeWM » selon le frottement et le
   moteur. Avec LeHami à 0 partout en J1, chaque case de cette carte serait au plancher pour lui : J2 tel quel coûterait
   de l'argent pour mesurer un écart déjà connu. Recommandation : ne pas lancer J2 maintenant ; d'abord le diagnostic
   gratuit du point 2, puis une décision sur le point 3.
2. **Pourquoi LeHami diverge sur le pendule faible et pas sur le jeu de J0.** Diagnostic possible sur le Mac, sans
   dépense : R² du déroulé en boucle ouverte à 10, 20, 40, 80 pas sur les épisodes de test de J1 (rivale « précision
   longue »), croissance du gramien pas à pas, et la même mesure le long des 8 pas du déroulé supervisé. Pas encore fait.
3. **Allonger le déroulé supervisé de LeHami (8 → 16 ou 32 pas).** C'était « à évaluer si J1 montre un échec du
   gradient sur LeHami » (JOURNAL, 17/11, 14 h 10) : la condition est remplie. Cela demande de réentraîner (dépense,
   feu vert de Captain). Marqué « à évaluer », pas adopté.
4. **Affirmation 2** reste non lisible tant que LeHami ne lève pas de façon répétée.
