# Diagnostic de l'échec de LeHami en boucle fermée : lectures écrites AVANT tout chiffre (24/11, soir)

Demande de Captain (24/11) : comprendre pourquoi LeHami échoue encore après J1-bis, et pourquoi le projet n'avance pas.
Fil « Comprendre pourquoi least-action-wm échoue encore ». Gratuit, sur le Mac, aucun fichier du fil J1-bis modifié.
Au moment d'écrire, seuls sont connus les comptes de la graine 0 cités dans la passation (V monté 2/800, gardé 0 ;
VK 11/800, 1 ; B 166/800, 14) et les nombres de la porte. Aucune des quantités ci-dessous n'a été calculée.

## Question
Une commande par modèle échoue pour l'une de trois raisons (ou plusieurs) :
- **C1, modèle optimiste** : le modèle prédit que le plan choisi mène au but, la vraie physique dément.
- **C2, coût mal placé** : le minimum du coût dans le latent n'est pas « en haut, immobile », ou il ne sépare pas
  « en haut » de « passe en haut vite » ou de « presque en haut ».
- **C3, recherche** : le modèle classerait premier un bon plan, mais le planificateur ne le trouve pas.
Hypothèses de la passation : H1 (porte ≠ besoin du planificateur) recouvre C1 et C2 ; H2 (modèle trop stable) est un
cas de C1 testé à part (test 4) ; H3 (objectif ou échelle) = C2 ; H4 (cap) se lit sur l'ensemble.

## Modèles
Graine 0 d'abord ; graines 1 et 2 et K ajoutées quand leurs évaluations arrivent (mêmes calculs, aucun changement).
- Bras du lot : V (J1b a0q), VK (J1b a0qK), B (J1b b0s), rendu à L_max = 1,4 ; K (J1 a0qK), L_max = 1,0.
- Références qui planifient sur le même pendule : b3f de J1 (16 tenus sur 20 à H = 81) et b0s de J1.
- Référence qui ne planifie pas, même pendule : a0q de J1.
- σ de chaque modèle : `eval_j1.train_features` sur son jeu d'entraînement, comme à l'évaluation.
Le but et le coût sont exactement ceux de l'évaluation (`ModelWorld`, `goal_cost`, λ mis à part).

## Unité commune : le coût du vrai état vu par l'encodeur
Pour un vrai état, on rend les images de sa vraie trajectoire (L = m = 1) et on calcule le coût au but du modèle :
Ĵ_vrai. Le seuil « au but » du modèle, τ, est le 90ᵉ centile de Ĵ_vrai sur des états tirés dans la boîte du but
(|θ − π| < 0,1, |ω| < 0,5 ; 200 états, graine 0, chacun arrivé là sans couple depuis 3 images en arrière). Le coût
prédit par le modèle au bout d'un plan, Ĵ_préd, se compare à τ.

## Test 1 — le modèle croit-il à son plan ? (C1)
Données : les plans réellement choisis, condition GD, budget 1, H = 81, λ = 0,1 (et CEM même budget, à côté).
Pour chaque décision k et épisode e : contexte reconstruit des angles observés, plan joué jusqu'à son horizon
(forme « deadline ») dans le modèle → Ĵ_préd ; même plan joué dans la vraie physique depuis le vrai état → Ĵ_vrai
au même instant, et l'état vrai.
- *croyance* = part des décisions où Ĵ_préd < τ ; *déception* = part de ces décisions où Ĵ_vrai ≥ τ.
- **Lecture.** « C1 » si croyance ≥ 0,3 et déception ≥ 0,7. « Pas C1 » si croyance < 0,1 (le modèle ne voit même
  pas de plan gagnant : C2 ou C3, le test 2 tranche). Entre les deux : mixte, rapporté tel quel.
- Rapporté aussi : médiane de log(Ĵ_vrai / Ĵ_préd) par modèle.

## Test 2 — le modèle classe-t-il bien les plans ? (C2 contre C3)
20 départs de l'évaluation, H = 42, plans optimaux de la vraie physique en cache
(`runs/j1_analyse/probes/optimal_plans_H42.npz`). Candidats par départ : u*, α·u* (α = 0 ; 0,5 ; 0,8 ; 1,2, borné
à ±4), −u*, u* décalé d'un et de deux blocs, le premier plan choisi par le gradient du modèle (condition GD, budget 1,
H = 42, λ = 0,1), 40 plans au hasard uniformes par blocs (±4, graine 0). Vérité : coût de l'oracle au but
(sin θ, cos θ, ω/ω₀) à l'image 42.
- (a) ρ de Spearman entre Ĵ_préd et le coût de l'oracle, par départ, médiane sur les 20.
- (b) *optimum préféré* : part des départs où Ĵ_préd(u*) < Ĵ_préd(plan du gradient).
- (c) *marge* : médiane de Ĵ_préd(0,5 u*) / Ĵ_préd(u*).
- **Lecture.** « C3 (recherche) » si (b) ≥ 0,7 et ρ ≥ 0,5 : le modèle sait, le planificateur ne trouve pas.
  « C1/C2 (le modèle ou le coût) » si (b) < 0,3 : le modèle préfère son plan au vrai optimum, aucun planificateur ne
  peut s'en sortir. Entre les deux : mixte.

## Test 3 — le but est-il au bon endroit ? (C2)
Carte de Ĵ_vrai sur θ ∈ π + [−1,5 ; 1,5] (31 valeurs) × ω ∈ [−4 ; 4] (33 valeurs), chaque état arrivé sans couple
depuis ses images passées (intégration en arrière, sans frottement comme le banc).
- (a) distance de l'argmin à (π, 0), en (Δθ, Δω/ω₀).
- (b) *sensibilité à la vitesse* : Ĵ_vrai(π, ±2) / Ĵ_vrai(π ± 0,5, 0) ; oracle : comparaison du même rapport.
- **Lecture.** « C2 » si l'argmin est à plus de 0,3 rad ou plus de 1 rad/s du sommet, OU si le rapport (b) est plus
  de 4 fois plus petit que celui de l'oracle (le coût ne voit presque pas la vitesse : passer en haut vite paie).

## Test 4 — le modèle voit-il le pendule tomber ? (H2)
Départs θ = π ± {0,05 ; 0,1 ; 0,2}, ω = 0 (6 départs), passé sans couple obtenu en arrière ; 30 images sans couple
dans le modèle (Ĵ_préd(t)) et dans la vraie physique (Ĵ_vrai(t)). Sortie du but : première image où le coût ≥ τ.
- **Lecture.** « Trop stable » si la sortie du modèle est au moins 2 fois plus tardive que la vraie (médiane), ou
  absente sur 30 images alors que la vraie a lieu. « Trop instable » si 2 fois plus précoce.

## Preuve de chaque mesure dans les deux sens (règle 31)
- Sens normal : les références qui planifient (b3f, b0s de J1) doivent lire « pas C1 » ou mixte au test 1, ρ ≥ 0,5 au
  test 2 et pas « C2 » au test 3. Si b3f échoue à une mesure, cette mesure n'est pas lue sur les autres.
- Mutants, chacun doit faire basculer sa lecture :
  - test 2 : B dont l'encodeur d'action rend toujours l'embedding de u = 0 (couple ignoré) → ρ médian < 0,2 ;
  - test 3 : but déplacé (encodage de θ = π − 0,8 au repos) → argmin à plus de 0,3 rad du sommet ;
  - test 4 : modèle figé (le prédicteur rend son entrée) → « trop stable » ;
  - test 1 : même mutant figé, dont le plan est rejoué → croyance mesurée sans planification (contrôle de calcul :
    Ĵ_préd du figé = coût du contexte, quel que soit le plan).

## Ce que ce diagnostic ne fait pas
Aucun réglage gelé ne bouge, aucune dépense, aucune affirmation du protocole n'est lue ici. Les seuils ci-dessus sont
des repères de lecture posés avant les chiffres, pas des verdicts.

## Ajout (24/11, 18 h 50), écrit APRÈS avoir vu V graine 0 seulement, AVANT tout autre modèle
Observation hors règles sur V graine 0 : le coût du pendule pendu en bas, au repos (j_down du test 3), vaut 0,002,
sous le seuil τ = 0,44 ; « en haut » et « en bas » sont presque au même point du latent (écart q 0,32 ; a0q de J1 : 8,5).
Lecture ajoutée pour tous les autres modèles, avant de les regarder :
- **Test 3b, « le but distingue-t-il le haut du bas ? »** j_down / τ. « Aveugle haut/bas » si j_down < τ (pendu au
  repos compte comme au but). Rapporté aussi : écart ‖q_haut − q_bas‖ et sa part dans le coût.
- V graine 0 n'entre pas dans le décompte qui confirme cette lecture (c'est lui qui l'a suggérée) : elle se confirme
  si VK et V graines 1-2 sont aveugles, et si les modèles qui planifient (b3f, b0s de J1) ne le sont pas.

## Second ajout (24/11, 19 h 05), écrit APRÈS la graine 0 des 7 modèles, AVANT tout chiffre des 9 autres
Vu sur la graine 0 (exploratoire, défini après coup) : aucun modèle, pas même b3f, ne prédit que le vrai plan optimal
(H = 42) mène au but (Ĵ_préd(u*) < τ : b3f 1 départ sur 20, les autres 0). Mais ils diffèrent sur une question plus
faible : le vrai plan optimal vaut-il mieux, aux yeux du modèle, que ne rien faire ?
**R = médiane sur les 20 départs de Ĵ_préd(u*) / Ĵ_préd(plan nul)** (`test2.recog_ratio`). Graine 0 : b3f 0,16 ;
b0s de J1 0,40 ; B 0,43 ; K 0,52 ; VK 1,06 ; a0q de J1 1,09 ; V 2,84. Tenus en tout (40 conditions) : b3f 123,
b0s de J1 59, B 14, VK 1, a0q de J1 0, V 0 ; K inconnu. L'ordre de R est celui des tenus pour les 6 modèles connus.
**Prédictions sur les 9 modèles non vus** (V, VK, B graines 1 et 2 ; K graines 0, 1, 2), R calculé avant que leurs
évaluations n'arrivent (vers 21 h 30) :
- P-R1 : ρ de Spearman entre R et le total des tenus sur 40 conditions ≤ −0,5 sur ces 9 modèles.
- P-R2 : tout modèle avec R ≥ 1 tient au plus 2 épisodes en tout ; tout modèle avec R ≤ 0,5 en tient au moins 5.
  Rien n'est prédit pour 0,5 < R < 1.
Preuve dans les deux sens : le mutant « couple ignoré » doit donner R = 1 (le plan n'a aucun effet) ; l'oracle R ≈ 0.

### R des 9 modèles non vus, calculé le 24/11 entre 18 h 57 et 19 h 11 (heure des fichiers), AVANT de lire leurs résultats d'évaluation (`runs/diagnostic_echec/`)
V graine 1 : 1,46 ; V graine 2 : 3,32 ; VK graine 1 : 1,09 ; VK graine 2 : 0,54 ; B graine 1 : 0,34 ; B graine 2 : 0,35 ;
K graine 0 : 0,52 ; K graine 1 : 0,59 ; K graine 2 : 0,59.
Donc P-R2 prédit : V1, V2, VK1 tiennent au plus 2 en tout ; B1, B2 au moins 5 ; rien pour VK2 et K0-2.
Test 3b : V graines 1 et 2 aveugles haut/bas (j_down/τ = 0,01 et 0,00) ; VK graines 0-2 non (6 à 10) ; b3f, b0s de J1,
a0q de J1, B, K non. Selon la règle du premier ajout, la lecture « aveugle haut/bas » n'est PAS confirmée pour LeHami
en général (VK ne l'est pas) ; elle l'est pour le bras V (3 graines sur 3).
Transparence : les évaluations de la graine 2 (V, VK, B) sont arrivées sur le disque à 18 h 51, avant ce calcul. R ne les
lit pas (il ne dépend que du modèle et des plans optimaux en cache), et leurs comptes n'ont pas été lus avant cette note.
