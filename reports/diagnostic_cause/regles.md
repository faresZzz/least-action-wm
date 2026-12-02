# Chercher la cause de l'échec de LeHami : lectures écrites AVANT tout chiffre (25/11)

Demande de Captain (25/11, 10 h 04) : trouver si la cause vient de l'architecture, des données, de la fonction de score
ou d'autre chose, puis la résoudre sans tricher. Plan en 4 étapes validé le 25/11 (passation
`.agents/notes/passation/lawm-faire-reussir.md`). Gratuit, sur le Mac. Script : `scripts/diagnostic_cause.py`.
Sorties : `runs/diagnostic_cause/` (ignoré par git).

Au moment d'écrire, sont connus : R (prédit) de chaque modèle (JOURNAL « 24/11 (nuit) ») et le fait que V confond haut et
bas (j_down/τ ≤ 0,01). Aucune quantité ci-dessous n'a été calculée.

## Étape 1 — le score voit-il la vérité, sans le prédicteur ?

**Mesure.** Mêmes 20 départs et mêmes plans que R (test 2 du diagnostic, H = 42, u* en cache
`runs/j1_analyse/probes/optimal_plans_H42.npz`). Pour chaque plan, on joue le plan dans la **vraie physique** depuis le
vrai état, on rend les vraies images et on calcule le coût au but du modèle sur la fenêtre des n_frames dernières vraies
images (même fenêtre que celle que le prédicteur imagine : fin du plan, plus `lag` images sans couple pour b3f).
Aucun prédicteur, aucun angle vrai dans le score : seulement encodeur + score.
- **R_vrai** = médiane sur les 20 départs de Ĵ_vrai(fin vraie sous u*) ÷ Ĵ_vrai(fin vraie sous le plan nul).
- *f_but* = part des 20 départs où Ĵ_vrai(fin vraie sous u*) < τ (le « au but » du modèle, même τ que le diagnostic).
- *ρ_vrai* = médiane sur les départs du ρ de Spearman entre Ĵ_vrai et le coût de l'oracle, sur les mêmes 49-50
  candidats que le test 2 (u*, α·u*, −u*, décalés, plan du gradient, 40 au hasard).
- *Facteur prédicteur* P = R ÷ R_vrai (R relu du test 2, pas recalculé à la main). log R = log R_vrai + log P :
  la part de l'échec due au score et la part due au prédicteur.

**Lecture, par modèle.**
- « Score voit » si R_vrai ≤ 0,2 ; « score aveugle » si R_vrai ≥ 0,5 ; entre les deux « score flou ».
- Cause **score / encodeur / données** (étapes 3 et 4) si le score est aveugle ou flou.
- Cause **prédicteur** (étape 2) si le score voit et R ≥ 0,5, ou si P ≥ 3.
- Les deux peuvent être vrais à la fois ; on les rapporte tous les deux.

**Modèles.** Graine 0 : V, VK, K, B, a0q J1, b0s J1, b3f. Si la lecture d'un bras dépend de la graine (V, VK, K
s'écartent l'un de l'autre), graines 1 et 2 ensuite, sans rien changer.

**Preuve dans les deux sens (règle 31).**
- Sens normal : b3f et b0s J1 (qui planifient) doivent lire « score voit ». Si l'un échoue, R_vrai n'est pas lu sur
  les autres modèles (la mesure ou le seuil est faux).
- Mutant qui doit échouer, `goal_down` : B dont le but est encodé pendule en bas au repos (θ = 0 sur toutes les images,
  défaut réaliste : convention d'angle inversée) → doit lire « score aveugle » (R_vrai ≥ 0,5).
- Mutant plus fin, `goal_moved` (but à θ = π − 0,8, celui du diagnostic) : R_vrai doit être au moins 3 fois celui de B.
  S'il ne l'est pas, la mesure est moins sensible qu'on le pense : on le dit, sans changer les seuils.

**Prédictions écrites avant.** V : score aveugle (il confond haut et bas). b3f, b0s J1, B : score voit. VK, K, a0q J1 :
pas de prédiction.

## Étape 1 — résultats (25/11, 11 h 20, graine 0) et lecture
Contrôles : b3f 0,081 et b0s J1 0,023 lisent « voit » ; `goal_down` 39,5 lit « aveugle » ; `goal_moved` 0,181, soit
9,5 fois B (0,019). La mesure est lue.

| modèle | R_vrai | R (prédit) | P = R ÷ R_vrai | score |
| --- | --- | --- | --- | --- |
| b3f | 0,081 | 0,16 | 2,0 | voit |
| b0s J1 | 0,023 | 0,40 | 17 | voit |
| B | 0,019 | 0,43 | 22 | voit |
| V | 7,3 | 2,84 | 0,39 | aveugle |
| VK | 0,103 | 1,06 | 10 | voit |
| K | 0,008 | 0,52 | 65 | voit |
| a0q J1 | 0,007 | 1,09 | 156 | voit |

Lecture : V → score aveugle (prédiction tenue), étapes 3-4. VK, K, a0q J1 → le score voit la vérité, la panne est dans
le prédicteur (P de 10 à 156), étape 2. Les jumeaux LeWM perdent aussi beaucoup dans le prédicteur (P 17-22, sauf b3f 2),
mais partent assez bas pour rester sous 0,5.

## Étape 2 — où le déroulé imaginé quitte-t-il la vérité ? (écrit avant les chiffres, 25/11, 11 h 25)

**Modèles.** VK, K, a0q J1 (cause prédicteur) contre B, b0s J1, b3f (graine 0). V seulement en annexe.

**Mesures**, sur les 20 départs, sous u* et sous le plan nul, image par image k = 1 … 42. La vérité à l'image k est la
fenêtre des vraies images rendues (comme à l'étape 1). L'échelle est celle du score : d(a, b) = coût au but du modèle
entre deux vecteurs de traits, divisé par J_bas = Ĵ_vrai(pendule en bas au repos), l'écart haut-bas que voit le score.
- n_libre(k) = d(traits imaginés en boucle libre depuis le vrai contexte, traits vrais à k) ÷ J_bas.
- n_1pas(k) = même chose quand le prédicteur part du vrai contexte à k − 1 et ne fait qu'un pas (erreur d'un pas).
- t_div = première image où n_libre ≥ 0,5 (médiane sur les départs ; 43 si jamais).
- dép_action = médiane n_libre(42 | u*) ÷ médiane n_libre(42 | plan nul).

**Lecture.**
- « Erreur d'un pas » si la médiane de n_1pas (sur k et départs, sous u*) ≥ 0,1 : la carte d'un pas est déjà fausse.
- « Dérive accumulée » si n_1pas < 0,1 et n_libre(42 | u*) ≥ 0,5 : chaque pas est juste mais la boucle libre dérive.
- « Liée à l'action » si dép_action ≥ 3 : le modèle se trompe surtout quand le couple pompe de l'énergie.
- « Propre à l'architecture » si t_div de VK, K ou a0q J1 est au moins 2 fois plus précoce que celui de B ou b0s J1 sur
  les mêmes données (VK contre B ; K et a0q J1 contre b0s J1).

**Deux sens (règle 31).** Sens normal : b3f (P = 2) doit avoir n_libre(42 | u*) < 0,5. Mutants sur B, qui doivent faire
basculer leur lecture : `no_action` (couple ignoré) → dép_action ≥ 3 et n_libre(42 | u*) ≥ 0,5 ; `frozen` (le prédicteur
rend son entrée) → n_1pas ≥ 0,1. Si un mutant ne bascule pas, sa mesure n'est pas lue.

**Prédictions.** Aucune sur l'erreur d'un pas. LeHami : liée à l'action (LeHami conserve l'énergie par construction ;
pomper exige que le couple passe par l'encodeur d'action).

## Étape 2 — résultats (25/11, 11 h 45, graine 0) et lecture
Contrôles : b3f n_libre(42 | u*) = 0,09 < 0,5 ; `no_action` dép_action 93 et n_libre 1,06 ; `frozen` n_1pas 0,17. Les
trois mesures sont lues.

| modèle | n_1pas | n_libre(42 \| u*) | n_libre(42 \| nul) | t_div | dép_action | lecture |
| --- | --- | --- | --- | --- | --- | --- |
| b3f | 0,009 | 0,09 | 0,07 | 43 | 1,3 | rien |
| b0s J1 | 0,098 | 0,54 | 0,20 | 42,5 | 2,7 | dérive accumulée |
| B | 0,027 | 0,46 | 0,011 | 40 | 40 | liée à l'action |
| K | 0,010 | 0,50 | 0,010 | 42 | 52 | dérive, liée à l'action |
| VK | 0,046 | 1,58 | 0,83 | 37 | 1,9 | dérive accumulée |
| a0q J1 | 0,160 | 1,27 | 0,47 | 7 | 2,7 | erreur d'un pas |
| V (annexe) | 31,6 | 448 | 246 | 1 | 1,8 | échelle J_bas = 0,002 : illisible |

Correction (25/11, 13 h) : pour b3f seul (retard d'une image), la boucle libre était décalée de `lag` pas ; corrigée,
b3f donne n_libre(42 | u*) = 0,045 (au lieu de 0,09), dép_action 1,4 : le contrôle tient toujours. Les autres modèles ont
lag = 0 et ne changent pas.

Lecture :
- a0q J1 : erreur d'un pas, t_div 7 contre 42,5 pour son jumeau b0s J1 → **propre à l'architecture** (a0q sans K).
- K (a0q + K, mêmes données) n'a plus d'erreur d'un pas (0,010, comme b3f) : le terme K répare la carte d'un pas.
- K et B : boucle libre juste jusqu'à l'image 36 environ, puis l'erreur saute à l'image 42, seulement sous u*
  (dép_action 40-52). L'image 42 est celle où u* amène le pendule en haut : **l'erreur se loge au sommet**, chez LeHami
  comme chez LeWM. Piste données (sommet rare), étape 4.
- VK : dérive sous les deux plans (0,83 même au repos) : pas seulement le sommet.
- Prédiction « LeHami : liée à l'action » : tenue pour K, pas pour VK ni a0q J1.

## Étape 4 — l'erreur vient-elle du sommet mal couvert ? (écrit avant les chiffres, 25/11, 11 h 50)

**Mesure.** Les n_1pas de l'étape 2 (sous u*, 20 départs × 42 images) rangés selon l'état vrai à l'image k :
*bas* |θ̃| < π/2, *montée* π/2 ≤ |θ̃| < π − 0,5, *sommet* |θ̃| ≥ π − 0,5 (θ̃ = θ ramené dans ]−π, π]).
Couverture : part des images d'entraînement (découpage du modèle) dans chaque zone, même définition.
- rapport_sommet = médiane n_1pas au sommet ÷ médiane n_1pas en montée.

**Lecture.** « Cause données » pour un modèle si rapport_sommet ≥ 3 ET couverture du sommet ≤ 1 % des images.
« Pas les données » si rapport_sommet < 1,5.

**Deux sens.** Mutant `frozen` sur B : son erreur vient de la vitesse (forte en bas et en montée), pas du sommet → doit
lire rapport_sommet < 1,5. Pas de contrôle positif disponible sans réentraîner : un « cause données » sera donc confirmé
par la réparation (réentraîner avec le sommet couvert), pas par cette mesure seule.

**Modèles.** K, VK, B, b0s J1, b3f, a0q J1 (graine 0).

## Étape 3 — V : la panne est-elle dans le score ou dans l'encodeur ? (écrit avant les chiffres, 25/11, 11 h 55)

**Mesure.** Mêmes 20 départs, plans u* et nul, fins vraies (comme R_vrai) et fins imaginées (comme R). Sur les mêmes
traits, cinq scores sans étiquette (aucun angle vrai) :
- *actuel* : celui de l'évaluation ; *q seul* ; *p seul* (moitiés des traits ; LeWM : z et z − z_préc) ;
- *σ du but* : σ mesuré sur 200 fenêtres d'images prises dans la boîte du but (celles de τ), plancher 0,1 × sa médiane comme à l'évaluation ;
- *but moyen* : but = moyenne des traits de ces 200 fenêtres au lieu du seul clip au repos.
Pour chacun : R_vrai et R.

**Lecture.** « Cause score » si au moins un autre score donne R_vrai ≤ 0,2 et R ≤ 0,5 : réparable sans réentraîner.
« Cause encodeur ou données » si tous les scores gardent R_vrai ≥ 0,5 : le latent lui-même ne sépare pas haut et bas.
Sinon « mixte ».

**Deux sens.** Sens normal : sur B, chaque score doit garder R_vrai ≤ 0,2 (les scores de rechange ne sont pas cassés).
Contrôle positif : B avec `goal_down` (panne placée dans le score) doit lire « cause score » (le but moyen et le σ du but
sont refaits avec le bon but, ils doivent la réparer). Contrôle négatif d'une panne d'encodeur : aucun mutant réaliste
disponible sans réentraîner ; on le dit.

**Modèles.** V graines 0, 1, 2 ; contrôles B graine 0 et B `goal_down`. **Prédiction** : cause encodeur (distance q
haut-bas 0,004 déjà mesurée).

## Étapes 3 et 4 — résultats (25/11, 12 h 15) et lecture

**Étape 4.** Contrôle : `frozen` rapport 0,12 → « pas les données » (tenu). Couverture de la zone sommet : 5,6 % des images
(weak) et 4,9 % (varie), pas ≤ 1 % : la zone |θ̃| ≥ π − 0,5 n'est pas rare (le 0,14 % de la passation comptait le sommet
lent, pas cette zone). Rapports : K 4,8 et VK 2,6 (mixte, faute de rareté) ; B 1,15, b0s J1 0,61, b3f 1,17, a0q J1 0,11
(pas les données). En valeur, l'erreur d'un pas de K au sommet (0,010) égale celle de b3f (0,008). **Lecture : les données
ne sont pas la cause** ; le saut de K à l'image 42 vient de l'erreur accumulée sur 42 pas, pas d'une carte fausse au sommet.

**Étape 3.** Contrôle positif : B `goal_down` lit « cause score » (le but moyen rend R_vrai 0,019, R 0,43). Sens normal
sur B : actuel 0,019, q seul 0,005, σ du but 0,000, but moyen 0,019 (≤ 0,2) ; **p seul 0,84 échoue** → p seul n'est lu
sur aucun modèle. V, graines 0, 1, 2 : tous les scores gardent R_vrai ≥ 0,84 (meilleur : σ du but 0,84 ; 1,02 ; 1,61).
**Lecture : V → cause encodeur ou données** (prédiction tenue), réparable seulement en réentraînant. VK (mêmes données,
avec K) n'a pas ce défaut : le terme K protège l'encodeur.

Constat non prévu : sur B, le score « σ du but » ramène R de 0,43 à 0,18 (b3f : 0,16).

### Ajout avant chiffres (12 h 20) : les scores de rechange réparent-ils les modèles dont le score voit ?
Même mesure de l'étape 3 sur K, VK, a0q J1, b0s J1, b3f (graine 0). Lecture : un score de rechange (sauf p seul)
« répare sans réentraîner » un modèle si R_vrai ≤ 0,2 et R ≤ 0,5 alors que l'actuel a R > 0,5 ; il « aide » si R baisse
d'au moins un tiers. Un R ≤ 0,5 n'est qu'une porte : la réparation n'est établie qu'en boucle fermée.

**Résultats de l'ajout (12 h 30).** R avec « σ du but » (actuel entre parenthèses) : VK 0,19 (1,06) → **répare** ;
K 0,30 (0,52) → **répare** ; a0q J1 1,17 (1,09) → rien ; b0s J1 0,18 (0,40) et b3f 0,09 (0,16) → aide ; B 0,18 (0,43) → aide.
« q seul » aide aussi (VK 0,34, K 0,36). R_vrai reste ≤ 0,2 partout. Le score « σ du but » utilise 200 clips d'images
pris près du but : c'est plus d'information que le seul clip du but au repos, à dire dans tout résultat.

## Bilan de la recherche de cause (25/11)
- **V** (a0q, données variées) : encodeur qui confond haut et bas ; aucun score ne le répare → réentraîner (avec K).
- **a0q J1** (a0q, données faibles) : prédicteur faux dès le premier pas (t_div 7 contre 42,5 pour son jumeau) ; aucun
  score ne le répare → architecture ; le terme K corrige cette carte (K : erreur d'un pas 0,010).
- **K, VK** : encodeur et carte d'un pas justes ; la dérive sur 42 pas pèse, mais surtout le score actuel pondère mal
  les traits près du but. Le score « σ du but » ramène R sous 0,5 (porte), sans réentraîner. À établir en boucle fermée.
- **Données** : pas la cause mesurée.

## Étape 5 — le score « σ du but » fait-il planifier en boucle fermée ? (écrit avant les chiffres, 25/11, 12 h 10)

Exploratoire : ne change aucun réglage gelé du protocole (décision de Captain). Boucle de l'évaluation telle quelle
(`eval_j1.run_chunked`), seul σ change : `fit_sigma` sur les 200 fenêtres de la boîte du but (plancher 0,1 × médiane).
Script `scripts/eval_sigma_but.py`, sorties `runs/diagnostic_cause/eval_sigma_but/`. Gradient, budget 1, λ = 0,1,
H = 81 et 42, graine 0, sur le Mac.

Tenus sur 20 avec le score actuel (déjà au disque) : K 0 et 0 (H81, H42) ; VK 0 et 0 ; B 0 et 1 ; b0s J1 6 et 3 ;
a0q J1 0 et 0 ; b3f 14 et 8.

**Lecture.** « Le score répare » un bras LeHami s'il tient au moins 5 épisodes sur 20 (seuil de la porte de J1) à H 81
ou 42. Chaque LeHami est rapporté à côté de son jumeau sous le même score (VK contre B, K contre b0s J1).
**Deux sens.** Contrôle négatif : a0q J1 (R inchangé, 1,17) doit rester à au plus 1 tenu sur 20 aux deux horizons ;
sinon le gain vient d'autre chose que ce que R mesure. Côté positif : les jumeaux (R 0,40 → 0,18 et 0,43 → 0,18)
doivent tenir au moins autant qu'avant.
**Prédiction.** Au moins un des deux LeHami (K, VK) atteint 5 sur 20 à H 81.

## Étape 6 — la correction par l'écart observé (papier 2611.24778) : l'écart persiste-t-il ? (écrit avant les chiffres, 25/11, 13 h)

Demande de Captain (25/11, 12 h 54) : tester la correction du papier « Counterfactual World Models » (Balestriero,
LeCun, Varaku) : à chaque replanification, ajouter au futur imaginé l'écart vu entre l'état prédit et l'état réel
(commande « sans décalage »). Le papier prévient : sans perturbation qui persiste, elle fait perdre 4 à 15 points.
Notre pendule n'a pas de perturbation ; l'écart serait l'erreur du modèle. D'où une mesure d'abord (6a), la boucle
fermée ensuite seulement si 6a le permet (6b).

**6a, mesure.** Le long des 20 vrais plans u* (H = 42), dans l'espace des traits et la métrique du score (actuel), pour
k = 6, 12, …, 36 : r(k) = traits vrais à k − traits prédits à k depuis le vrai contexte à k − 6 sous les vrais couples
(6 images = une période de replanification). Persistance :
ρ_rés = Σ ‖r(k + 6) − r(k)‖² ÷ Σ ‖r(k + 6)‖² (somme sur k et départs ; ‖·‖ normé par σ comme le score).
ρ_rés < 1 : réutiliser l'écart d'avant réduit l'erreur suivante ; ρ_rés ≥ 1 : il l'aggrave.
**Lecture.** « Persistant » si ρ_rés ≤ 0,5 → 6b. « Non persistant » si ρ_rés ≥ 1 → on abandonne la correction.
Entre les deux : on rapporte, sans 6b.
**Modèles.** K, VK, B, b0s J1, b3f (graine 0).
**Deux sens.** Mutants sur B : `biais` (le prédicteur ajoute un décalage fixe à chaque pas, erreur persistante par
construction) → doit lire ρ_rés ≤ 0,5 ; `bruit` (bruit indépendant à chaque pas, même taille que le biais) → doit lire
ρ_rés ≥ 1. Si l'un ne bascule pas, la mesure n'est pas lue.

**6b, boucle fermée (seulement si 6a « persistant » pour K ou VK).** Même boucle que l'étape 5 (gradient, budget 1,
λ = 0,1, H 81 et 42), avec la correction : à chaque décision, r = traits du contexte observé − traits que le modèle
prédisait pour cet instant à la décision précédente (sous les couples joués) ; r est ajouté aux traits de fin dans le
coût. Lecture : « la correction aide » si les tenus augmentent d'au moins 3 sur 20 à un horizon sans baisser de plus
de 1 à l'autre, à score égal (le même que l'étape 5).

### 6a — premier passage (25/11, 13 h 20) et ajout avant le second
Contrôle `bruit` tenu (ρ_rés 2,01). **Contrôle `biais` raté** (1,66 au lieu de ≤ 0,5) : un décalage fixe ajouté au
latent à chaque pas ne donne pas un écart fixe sur 6 images, car la dynamique apprise le transforme selon l'état.
La mesure n'est donc pas lue tel quel. Lectures brutes, gardées : B 1,74 ; b3f 2,10 ; b0s J1 2,15 ; K 1,55 ; VK 1,39.
Ajout écrit avant le second passage : contrôle positif `biais_sortie`, un décalage fixe ajouté aux traits prédits (le
cas que la correction du papier vise : un écart de sortie qui reste). Il doit lire ρ_rés ≤ 0,5. C'est un contrôle
faible (il passe dès que le décalage domine) : il montre seulement que la mesure voit un écart qui persiste. Seuils
inchangés.
**Second passage (13 h 35).** `biais_sortie` 0,26 → « persistant » (tenu) ; `bruit` 2,01 (tenu). La mesure est lue.
Tous les modèles lisent « non persistant » : K 1,55, VK 1,39, B 1,74, b0s J1 2,15, b3f 2,10. Réutiliser l'écart d'une
décision à la suivante augmenterait l'erreur de 40 à 115 %. **6b n'est pas lancé** (règle). Cela rejoint l'avertissement
du papier : sans perturbation qui dure, la correction coûte de la réussite ; ici l'écart est l'erreur du modèle, qui
change d'une décision à l'autre.

## Étape 5 — résultats (fini le 25/11 après la coupure du Mac ; aucune condition relancée) et lecture

Tenus sur 20 avec « σ du but » (score actuel entre parenthèses), H 42 puis H 81 :
K 0 et 0 (0 et 0) ; VK 0 et 0 (0 et 0) ; a0q J1 0 et 0 (0 et 0) ; B 0 et 1 (1 et 0) ; b0s J1 7 et 5 (3 et 6).
Contrôle négatif a0q J1 tenu (≤ 1). Jumeaux : à peu près inchangés (B ±1 ; b0s J1 +4 à H 42, −1 à H 81).
**Lecture : le score ne répare pas.** Aucun LeHami n'atteint 5 sur 20 ; **prédiction réfutée**. R passé sous 0,5
(VK 0,19, K 0,30) ne suffit pas : b0s J1, avec R 0,40, tient 5 à 7. R (plan optimal contre plan nul) est nécessaire,
pas suffisant : il ne dit rien de la pente que suit le gradient entre ces deux plans. Piste suivante, non mesurée ici :
la fidélité des sensibilités (cosinus de J1 : LeHami −0,10 contre 0,99 pour LeWM) sur K et VK.

## Étape 7 — pourquoi le gradient ne trouve pas le plan : préférence et pente (écrit avant les chiffres, 25/11, 16 h 30)

Demande du 25/11 (passation `.agents/notes/passation/lawm-pente-gradient.md`). Gratuit, sur le Mac (2 cœurs, le pilote CTE
tourne). Script : `scripts/diagnostic_pente.py`. Sorties : `runs/diagnostic_cause/step7_*`. Score « σ du but » pour tous
les modèles (le même que l'étape 5). Graine 0. Mêmes 20 départs, H = 42, u* en cache (comme R et le test 2).
Déjà fait, non refait : la préférence (b) du test 2 avec l'ancien score (VK 0,00, B 0,00, b0s J1 0,55, b3f 0,70 ; K non
mesuré) ; la fidélité des sensibilités d'état (∂θ_H/∂u, sonde) sur les modèles de J1. Nouveau ici : la préférence sous
« σ du but », et la pente **du coût** lui-même, celle que suit le gradient.

**7a, préférence.** p = part des 20 départs où l'objectif du planificateur (score + effort, λ = 0,1) vaut moins à u* qu'au
premier plan que le gradient a choisi en boucle fermée sous « σ du but » (étape 5, `gd_b1_H42_lam0.1`, 1re décision).
Rapporté aussi à λ = 0 (comparable au test 2). Modèles : K, VK, B, b0s J1.
**Lecture.** « Le modèle veut u*, la recherche échoue » si p ≥ 0,7 ; « le modèle ne veut pas u* » si p < 0,3 (aucune
pente ne peut alors mener à u*) ; entre les deux : mixte.
**Deux sens.** Le même calcul avec le coût de l'oracle (vraie physique, but (sin θ, cos θ, ω/ω₀)) doit donner p_oracle ≥
0,9 (u* atteint le but, pas le plan du gradient) ; mutant `decale` (u* du départ e + 1 donné au départ e, erreur
d'indice réaliste) : p_oracle doit tomber sous 0,5. Si l'un ne bascule pas, 7a n'est pas lu.

**7b, pente.** Aux points u = α·u*, α ∈ {0 ; 0,25 ; 0,5 ; 0,75} (le chemin entre le départ chaud du gradient, 0, et u*) :
g_préd = ∇_u Ĵ_préd(u) (autograd, exactement ce que suit le planificateur, score seul, λ = 0) ; g_vrai = ∇_u J_vrai(u),
J_vrai = le même score sur les vraies images de fin (étape 1), en différences centrées (pas ε = 0,05 N·m par bloc, le
rendu n'est pas dérivable) ; g_or = ∇_u du coût de l'oracle (autograd sur la vraie physique).
Mesures (médiane sur les 20 départs et les 4 points) : **c = cos(g_préd, g_vrai)** (le prédicteur rend-il la pente du score
vrai ?) ; à côté, cos(g_vrai, g_or) (la pente du score vrai suit-elle celle du vrai but ?) et cos(−g, u* − u) pour g_préd
et g_vrai (la descente va-t-elle vers u* ?), rapportés sans lecture. Modèles : K, VK, B, b0s J1, b3f.
**Lecture.** « La pente suit » si c ≥ 0,7 ; « la pente ne suit pas » si c ≤ 0,3 (le gradient est mené ailleurs que par le
vrai score : faute du prédicteur) ; entre les deux : mixte.
**Deux sens.** Contrôle positif : b0s J1 (qui planifie) doit lire c ≥ 0,7, sinon 7b n'est pas lu. Mutant `signe` sur b0s
J1 (l'encodeur d'action reçoit −u : convention de signe inversée) : doit lire c ≤ 0,3. Contrôles de calcul : différences
finies contre autograd sur Ĵ_préd et sur le coût de l'oracle, cos ≥ 0,99 ; g_vrai à ε et à ε/2, cos ≥ 0,95 (le rendu en
pixels ne casse pas la dérivée). Un contrôle de calcul raté : le pas ε est revu et noté, avant toute lecture.

**Ce que ça décide.** Si K et VK lisent « ne veut pas u* » : la recherche n'est pas en cause, la piste pente s'arrête.
Si « veut u* » et « la pente ne suit pas » : le prédicteur égare le gradient (piste : apprendre avec K une dynamique dont
les dérivées sont justes). Si « veut u* » et « la pente suit » : la pente vraie elle-même ne mène pas à u* (paysage),
lu sur cos(−g_vrai, u* − u). Aucun réglage gelé ne bouge, aucune dépense.

### 7b — contrôle de calcul raté et mesure de remplacement (25/11, 16 h 45, avant tout chiffre de K, VK, B, b3f)
Premier passage sur b0s J1 seul : g_vrai vaut **exactement 0** au départ 1 pour α ≤ 0,5 (cosinus indéfini). Cause : le
rendu (PIL, sans anticrénelage) ne bouge pas d'un pixel pour 0,05 N·m sur un bloc ; près du bas, même 0,25 N·m déplace
la masse de moins d'un pixel. La pente du score sur les vraies images est une marche d'escalier : **g_vrai par les pixels
est abandonné, non lu** (b0s J1, départ 0 : cosinus −0,89 ; 0,21 ; −0,62 ; −0,76, non lus).
**Remplacement, écrit avant les chiffres.** La pente du coût se décompose en (∂score/∂état de fin) × (∂état de fin/∂u).
La seconde partie a une vérité lisse : l'instrument R6(a) de J1 (`scripts/j1_long.py`, sonde refaite sur le jeu de J1,
sensibilités ∂(θ_H, ω_H/ω₀)/∂u_k le long de u*, H = 42, cosinus par âge, médiane par départ puis sur les 20), appliqué à
K et VK, qui ne l'ont jamais eu. **c_s** = médiane des 20 médianes. Références déjà au journal (J1, graine 0 à 4) : LeWM
0,99, LeHami −0,10 ; b0s J1 graine 0 est refait ici et doit retrouver sa valeur de J1 à 0,02 près (contrôle de calcul).
Sonde illisible (angle ≥ 0,1 rad ou ω ≥ 0,5 rad/s) : modèle rapporté, non lu.
**Lecture** inchangée : « la pente suit » si c_s ≥ 0,7, « ne suit pas » si c_s ≤ 0,3, mixte entre.
**Deux sens.** Mutant `signe` sur b0s J1 (même sonde) : doit lire c_s ≤ 0,3.
À côté, sans lecture : cos(g_préd, g_or), la pente du score prédit contre celle du vrai but, sur les mêmes 4 points
(b0s J1 donne l'échelle, puisque les deux coûts diffèrent même pour un modèle parfait).

## Étape 7 — résultats (25/11, soir ; lus le 26/11) et lecture
Sorties `runs/diagnostic_cause/step7_*.json`, script `scripts/diagnostic_pente.py`. Graine 0, score « σ du but ».

**Contrôles.** Calcul : différences finies contre autograd, cos 1,00 (Ĵ_préd et oracle, tous les modèles). b0s J1 refait :
sonde identique à J1 au chiffre près, c_s 0,989 (J1 : 0,989) → tenu. Mutant `signe` : c_s 0,02 ≤ 0,3 → tenu. **7b est lu.**
7a : p_oracle 1,00 ≥ 0,9 → tenu ; mutant `decale` : p_oracle **0,55**, pas sous 0,5 → **raté, 7a n'est pas lu** (règle).
Raison probable, notée sans changer la règle : le premier plan du gradient de b0s J1 rate souvent le but lui aussi, donc
le vrai plan d'un autre départ le bat une fois sur deux ; le mutant était trop faible.

**7b, pente des sensibilités le long de u*** (c_s, médiane des 20 ; quartiles ; départs ≥ 0,7) :
K **0,81** (0,20 – 0,95 ; 11/20) → « suit » ; VK **−0,02** (−0,39 – 0,82 ; 7/20) → « ne suit pas » ; b0s J1 0,99
(19/20). À côté, sans lecture : cos(g_préd, g_or) K 0,07, VK 0,32, b0s J1 0,77.
**7a, lectures brutes non lues** : p (λ = 0,1 et λ = 0 identiques) K 0,05, VK 0,00, B 0,00, b0s J1 0,60. Médiane de
objectif(u*) ÷ objectif(plan du gradient) : K 45, VK 6,1, B 54, b0s J1 0,67.

**Lecture.** K : la pente suit (sur un peu plus de la moitié des départs) ; la raison de l'échec n'est donc pas d'abord la
pente. Si 7a se confirme, le coût imaginé de K juge son propre plan bien meilleur que u* (rapport 45), ce qui rejoint la
dérive de K sur 42 pas (étape 2) : le modèle imagine mal la fin du vrai plan. VK : la pente ne suit pas, en plus.
**Ce que ça n'établit pas.** La préférence (7a) faute de contrôle tenu ; une seule graine. Pour lire 7a, il faut un
mutant plus fort écrit avant (par exemple u* remplacé par −u*), à décider.

### 7a — second contrôle négatif (26/11, 0 h 45, demande de Captain, écrit avant son chiffre)
Le contrôle proposé, −u*, est écarté avant tout calcul : le départ 0 est au repos en bas (0, 0), où −u* est le miroir
exact de u* et atteint le but ; et près du bas, −u* reste proche d'un plan qui monte. Il ne garantit donc pas l'échec.
**Mutant `nul`** (u* remplacé par le plan nul, comme un cache de plans lu vide) : le pendule reste en bas, au pire coût
de l'oracle (4/3), donc tout plan du gradient qui bouge le bat. Il doit lire p_oracle < 0,5 sur b0s J1 ; sinon 7a reste
non lu. Seuils et mesure inchangés. Limite : les chiffres bruts de 7a (K 0,05, VK 0, B 0, b0s J1 0,60) sont déjà connus ;
ce contrôle montre seulement que la mesure sait échouer, il ne les change pas.
**Résultat (26/11, 0 h 48).** Mutant `nul` : p_oracle **0,15** < 0,5 → tenu ; p_oracle 1,00 sur le vrai u* → tenu.
**7a est lu** : K 0,05 et VK 0,00 → « ne veut pas u* » ; B 0,00 « ne veut pas u* » ; b0s J1 0,60 « mixte ».
**Lecture (règle de l'étape 7).** K et VK lisent « ne veut pas u* » : la recherche n'est pas en cause et la piste pente
s'arrête. Leur coût imaginé juge leur propre plan bien meilleur que u* (rapport 45 pour K, 6,1 pour VK). Pour K, dont la
pente suit, la cause est ce qu'il imagine à la fin du vrai plan (dérive sur 42 pas, étape 2) ; VK cumule les deux.
Le jumeau B lit de même : ce n'est pas propre à LeHami sur le jeu varié.

## Étape 8 — le planificateur exploite-t-il les erreurs du modèle ? Ensemble pessimiste (écrit avant les chiffres, 26/11, 16 h 40)
Demande du 26/11 (passation `lawm-suite-apres-kl.md`). Gratuit d'abord, sur le Mac. Script : `scripts/ensemble_pessimisme.py`.
Sorties : `runs/diagnostic_cause/step8_*` et `runs/diagnostic_cause/eval_ensemble/`. Score « σ du but » (étape 5) pour
chaque membre. Mêmes 20 départs, u* en cache (H = 42), λ = 0,1, gradient budget 1 (réglages gelés).
**Idée.** Trois graines de K apprennent des erreurs différentes ; si le gradient trouve un plan où le modèle se trompe,
les graines doivent être en désaccord sur ce plan et d'accord sur u* (vraie physique, proche des données). Pénaliser le
désaccord (pessimisme) doit alors ramener le planificateur vers ce que le modèle sait prédire.
**Objectif de l'ensemble.** Les latents des graines ne vivent pas dans le même espace : le désaccord se mesure sur le coût.
J̃_k(u) = coût du but du membre k × (moyenne des j_bas ÷ j_bas_k), où j_bas_k = coût de la fenêtre « pendule au repos en
bas » pour le membre k (met les trois graines à la même échelle). J_β(u) = moyenne_k J̃_k + β · écart-type_k J̃_k (sur
les 3 membres, ddof 0) + effort (une fois, λ = 0,1). β ∈ {0 ; 1 ; 3}. Ensemble K = K graines 0, 1, 2 ; contrôle = b0s J1
graines 0, 1, 2.
**8a, où est le désaccord.** Pour chaque départ et chaque membre k : g_k = premier plan du gradient avec le seul membre k
(1re décision de la boucle, même graine du planificateur). D(u) = écart-type_k J̃_k(u). R = médiane sur (départ, membre)
de D(g_k) ÷ D(u*). Prédiction de l'exploitation : **R ≥ 2**.
**8b, préférence de l'ensemble.** p_β = part des 20 départs où J_β(u*) < J_β(plan_β), plan_β = premier plan du gradient
sur J_β (même définition que 7a, appliquée à l'ensemble). Prédiction : **p_β ≥ 0,3 pour β = 1 ou 3** (K seul : 0,05).
β* = le β ∈ {1 ; 3} au plus grand p_β (égalité : le plus petit).
**8c, boucle fermée sur le Mac** (ou sur une machine CPU louée si le Mac est pris, même code) : ensemble K à β = 0 et β*,
H 42 et 81, 20 départs. Prédiction : **au moins 5 tenus sur 20** à β* dans une des deux horizons, et au moins 3 de plus
qu'à β = 0 à la même horizon.
**Deux sens.**
- Code : avec trois copies du même membre, D = 0 partout et J_β = le coût du membre seul pour tout β (le test passe) ;
  mutant `ecart_lignes` (l'écart-type pris sur les lignes du lot au lieu des membres) : le test doit échouer. Dans la
  suite de tests.
- 8b : p_oracle (u* contre plan_β sous la vraie physique) ≥ 0,9 ; mutant `nul` (u* lu comme le plan nul) : p_oracle
  < 0,5. Sinon 8b n'est pas lu.
- 8c : l'ensemble b0s J1 à β* ne doit pas perdre : tenus ≥ ceux de b0s J1 graine 0 seule (étape 5 : 7 à H 42, 5 à H 81)
  moins 2, aux deux horizons. Sinon la pénalité casse aussi un modèle qui planifie : 8c n'est pas lu comme un succès.
**Lecture.**
- « Exploitation établie » : R ≥ 2, p_β* ≥ 0,3 et 8c tenu (contrôle tenu). Suite : la boucle de données (remède standard).
- « Désaccord localisé, pessimisme insuffisant » : R ≥ 2 mais 8b ou 8c non tenus. L'erreur exploitée est visible, la
  pénalité ne suffit pas ; la boucle de données reste le remède à essayer (elle corrige l'erreur là où le planificateur va).
- « Non concluant » : R < 2. Les graines se trompent de la même façon (biais commun, pas variance) : l'ensemble ne voit
  pas l'erreur, ce qui n'écarte pas l'exploitation. Décision à Captain avant toute dépense.
Dans les deux premiers cas, boucle de données : règles écrites avant son lancement, dans une entrée à part.
- Contrôle de calcul (ajouté 16 h 50, avant tout chiffre) : la préférence de K graine 0 seule, recalculée ici avec son
  propre premier plan, doit redonner 7a (0,05) et son plan être celui de la boucle de l'étape 5 (même graine du
  planificateur, même lot). Sinon le calcul est revu avant toute lecture.

## Étape 8 — résultats (26/11, soir) et lecture
Ensemble K (graines 0, 1, 2), Mac, 21 min (le Mac est partagé avec le pilote CTE). Sortie `runs/diagnostic_cause/step8_K.json`.
**Contrôles de calcul** : K graine 0 seule redonne p = 0,05 (7a : 0,05) et son premier plan est celui de la boucle de
l'étape 5 au chiffre près (écart max 0) → tenus. Tests de l'ensemble (copies / mutant `ecart_lignes`) → tenus.
p_oracle 1,00 aux trois β → tenu ; mutant `nul` non lancé (voir plus bas).
**8a** : R = **0,054** (règle : ≥ 2). Le désaccord est vingt fois **plus petit** sur les plans du gradient que sur u*
(médianes 11,9 contre 206). → « pas localisé ».
**8b** : p = **0,05 à β = 0, 1 et 3** ; chaque graine seule 0,05. → « ne ramène pas ».
**À côté, sans lecture** : coût prédit (moyenne des graines, à l'échelle du repos en bas = 2 604) : u* 718, plans du
gradient 32 ; désaccord relatif (écart ÷ moyenne) u* 0,27, plans 0,33 ; coût vrai (oracle) u* 0,012, plans 0,56.
**Lecture (règle) : « non concluant »**. Les trois graines font la **même** erreur : toutes jugent u* mauvais (718) et leurs
plans bons (32), alors que la vraie physique dit l'inverse (0,012 contre 0,56). C'est un biais commun, pas de la variance :
l'ensemble ne le voit pas, et la pénalité pousse même loin de u* (le désaccord y est plus grand). L'exploitation n'est
pas écartée : le planificateur va bien là où le modèle se trompe, mais tous les modèles se trompent pareil.
**Non lancés, et pourquoi** : 8c (boucle fermée, ≈ 3 h sur le Mac chargé) et le mutant `nul` de 8b ne peuvent pas changer
la lecture, qui se décide sur R (règle écrite avant). Ils restent à faire si on veut l'étape complète.
**Suite (règle)** : décision à Captain avant toute dépense. La boucle de données vise justement un biais commun (on ajoute
au jeu les trajectoires que le planificateur joue vraiment, le modèle apprend qu'elles ne mènent pas au but).

## Étape 9 — la boucle de données répare-t-elle le biais commun ? (écrit avant les chiffres, 26/11, 17 h 30)
Feu vert : Captain (26/11, Vast autorisé dans la limite du raisonnable après les vérifications gratuites), relayé par le
coordinateur. Script : `scripts/boucle_donnees.py`. Plafond de dépense **2 $**, coupure automatique, machine détruite.
**Données ajoutées.** Le planificateur de chaque graine de K (gradient budget 1, λ = 0,1, score « σ du but », forme à
échéance, réglages gelés) joue dans le vrai pendule, sans frottement comme le jeu de J1, depuis 20 départs neufs par graine
(θ0 ± 0,3, ω0 ± 0,5, graine 9000 + k ; aucun des 20 départs de test), à H 42 et H 81 : 120 épisodes de 155 images (5
libres + 150 jouées). Chacun est coupé en deux épisodes de 80 images ([0, 80) et [75, 155)), rendus comme le jeu de J1 :
240 épisodes ajoutés **à l'entraînement seulement** ; validation et test inchangés (ceux de J1). Jeu `weak_pendulum_boucle`.
**Entraînement.** Bras K (a0qK, mêmes réglages, même nombre d'époques), graines 0, 1, 2, depuis zéro, sur Vast. Bras « KD ».
**Mesures** (Mac, mêmes scripts et seuils que KL et l'étape 8) :
- **D1, biais** : coût prédit de u* ÷ coût prédit du premier plan du gradient (médiane des 20 départs, H 42) ; K : 718 ÷ 32
  ≈ 22. Prédiction : < 2 sur au moins 2 graines.
- **D2, préférence** (7a) : p ≥ 0,3 sur au moins 2 graines (K : 0,05).
- **D3, boucle fermée « σ du but »** (gradient budget 1, H 42 et 81, 20 départs de test) : au moins 5 tenus sur 20 dans
  une des deux horizons, sur au moins 2 graines (K : 0 partout).
- À côté, sans lecture : dérive n_libre(42 | u*) et dép_action (étape 2) ; tenus du jeu ajouté lui-même (ce que K jouait).
**Deux sens.**
- Données : un épisode du jeu de J1, refait par le code de la boucle à partir de ses états et couples, redonne ses images
  et ses couples au bit près ; mutant (angle de signe inversé au rendu) : le test échoue. Le manifeste : les nouveaux
  épisodes sont tous en entraînement, validation et test identiques à J1 ; mutant (nouveaux épisodes mis en validation) :
  le test échoue. Dans la suite de tests.
- Mesures : contrôles des étapes 2, 5, 7 refaits dans le même passage (p_oracle ≥ 0,9 ; b3f n_libre < 0,5) ; un contrôle
  raté : sa mesure n'est pas lue.
**Lecture.**
- « La boucle de données répare K » si D3 tient. Alors seulement : évaluation payante de la grille de J1-bis (≈ 1 $, dans
  le plafond restant), et deuxième tour de boucle discuté.
- « Le biais recule, la planification non » si D1 ou D2 tient et D3 non : un deuxième tour (données jouées par KD) est le
  pas suivant naturel, à proposer avec son coût.
- « Ne change rien » si ni D1 ni D2 ne tiennent : l'erreur n'est pas corrigée par les données jouées ; retour à Captain.

## Étape 9 — résultats (26/11, soir) et lecture
Données : 120 épisodes joués par K (aucun tenu, 1 levé), 240 épisodes ajoutés (jeu `weak_pendulum_boucle`, 1 140 épisodes,
tests de rendu au bit près et de manifeste tenus dans les deux sens). Entraînement : une 5070 Ti Vast, 3 graines × 35
époques, 17 h 30 – 19 h 45, **≈ 0,6 $** (plafond 2 $), instance détruite et vérifiée sur le compte.
**Contrôle** : p_oracle 1,00 / 0,95 / 1,00 aux trois β (≥ 0,9) → tenu.
- **D1, biais** (coût prédit de u* ÷ celui du premier plan du gradient, par graine) : **51, 58, 91** (K : ≈ 22 en
  moyenne des graines ; KD en moyenne des graines : 2 231 ÷ 34 ≈ 66) → **non tenue**, le biais grandit.
- **D2, préférence** : p = **0,00** sur les trois graines (K : 0,05) → **non tenue**.
- **D3, boucle fermée « σ du but »** : **0/20 tenus** partout (H 42 et H 81, trois graines ; un seul pendule levé) → **non
  tenue**.
- À côté : l'ensemble KD lit comme K (R = 0,049 ; p 0 à tout β). Coût vrai des premiers plans de KD : 1,41 (≈ pendule
  resté en bas, 4/3), contre 0,56 pour K ; le modèle les note pourtant 34. Dérive (étape 2) non mesurée.
**Lecture (règle) : « ne change rien »**. Les données jouées par le planificateur ne corrigent pas l'erreur qui compte :
le modèle juge toujours le vrai plan très mauvais, et il note bien un plan qui laisse le pendule en bas. Ces données ne
passent pas par la montée de u* ; l'erreur à corriger est là, pas sur les plans joués. Retour à Captain.
