# Chercher la cause de l'échec de LeHami : lectures écrites AVANT tout chiffre (25/11)

Demande de Captain (25/11, 10 h 04) : trouver si la cause vient de l'architecture, des données, de la fonction de score
ou d'autre chose, puis la résoudre sans tricher. Plan en 4 étapes validé le 25/11 (passation
`.agents/notes/passation/sld-faire-reussir.md`). Gratuit, sur le Mac. Script : `scripts/diagnostic_cause.py`.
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
