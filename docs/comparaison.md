# Comparaison des modèles et des normalisations

## PR AUC en validation croisée (train seulement, 3 plis)

| Modèle | standard | robust | minmax |
|---|---|---|---|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | 0.428 | 0.428 | 0.428 |
| rf | 0.417 | 0.417 | 0.418 |
| knn | 0.332 | 0.317 | 0.345 |

Nos chiffres diffèrent un peu de ceux du TP car nous avons une feature en plus (a_un_credit, séance 2).

## Meilleur réglage de chaque modèle

- logreg : C = 1.0
- hgb : learning_rate = 0.05, max_depth = None
- rf : max_depth = None, min_samples_leaf = 5
- knn : n_neighbors = 100

## Questions

1. La normalisation ne change pas hgb et rf : ce sont des arbres, ils coupent sur des seuils (« age < 40 ? »), et changer l'échelle d'une colonne ne change pas l'ordre des valeurs. La régression logistique bouge à peine car ses poids s'adaptent à l'échelle. knn est le plus touché, car il calcule des distances : une colonne avec de grandes valeurs écrase les autres.

2. Avec RobustScaler, knn est le moins bon à cause de pdays : plus de 75 % des clients ont pdays = -1, donc le 1er et le 3e quartile sont égaux et l'écart interquartile vaut 0. RobustScaler ne peut pas diviser par 0, donc il laisse pdays à son échelle d'origine (jusqu'à plusieurs centaines), et cette colonne domine les distances de knn.

3. k = 100 est au bord de la grille : le meilleur k est peut-être plus grand. Il faut élargir la grille (par exemple 150, 200, 300) et relancer, jusqu'à ce que le meilleur k ne soit plus au bord.

4. On cherche sur le train seulement pour garder la validation et le test intacts. La validation sert à choisir le modèle et le seuil, le test à annoncer le score final. Si on réglait les hyperparamètres dessus, les scores seraient trop optimistes et ne refléteraient plus de nouveaux clients.

## Choix du modèle (MLflow, normalisation standard)

| Modèle | seuil | cout_val |
|---|---|---|
| hgb | 0.10 | 28 395 € |
| rf | 0.15 | 29 560 € |
| logreg | 0.10 | 32 185 € |
| knn | 0.10 | 32 620 € |

1. On choisit hgb : c'est le coût le plus bas sur la validation (28 395 €, environ 1 200 € de moins que rf) et aussi la meilleure PR AUC en validation croisée (0.428). Il repère le mieux les clients qui vont souscrire, donc on rate moins de souscripteurs pour le même nombre d'appels.

2. On choisit sur cout_val et pas sur cout_test car le test doit rester un jeu jamais utilisé pour décider. Si on choisissait le modèle sur le test, son score deviendrait trop optimiste et ne dirait plus ce qui se passera sur de nouveaux clients. Le cout_test sert seulement à annoncer le résultat du modèle choisi.

## Registre de modèles (séance 4)

@champion : version 2, hgb (28 395 €) · @challenger : version 3, rf (29 560 €).

1. L'API chargera @champion et pas « version 2 » car @champion est une étiquette qu'on peut déplacer. Le jour où un meilleur modèle arrive, on déplace l'étiquette sur sa version, et l'API charge automatiquement le nouveau modèle sans qu'on touche à son code. Avec « version 2 » écrit en dur, il faudrait modifier et redéployer l'API à chaque changement de modèle.

2. Le challenger doit être un autre type de modèle pour être une vraie solution de secours. Deux modèles du même type font les mêmes erreurs : si le champion se trompe sur certains clients, ou casse face à de nouvelles données, un modèle du même type aurait sans doute le même problème. Un autre type (ici une forêt aléatoire face au gradient boosting) apprend différemment et peut prendre le relais.

## Dérive et réentraînement (séance 4)

1. On exclut month car bank-full.csv est rangé par date : chaque lot couvre d'autres mois de l'année que l'historique, donc la répartition de month change forcément (PSI > 10). C'est la saison, pas un changement des clients. Si on gardait month, on détecterait une dérive à chaque lot et on réentraînerait pour rien.

2. Chez nous, lot_3 respecte le contrat : toutes ses valeurs restent dans les règles (âges entre 18 et 95, catégories connues, campaign entre 1 et 100…). Ce n'est donc pas une erreur dans les données, c'est une dérive : chaque valeur est possible, mais la répartition a changé (plus de clients âgés, soldes plus élevés). Le contrat vérifie que chaque valeur est valide ; le PSI vérifie que la répartition reste la même.

4. Étape ② : pour age, balance et campaign, on compare la répartition des clients du dernier lot arrivé avec celle de l'historique (les 30 000 premiers clients, ceux sur lesquels le modèle en production a appris). On coupe l'historique en 10 tranches de même taille (déciles), on regarde la part de clients de chaque tranche dans l'historique et dans le lot, et le PSI mesure l'écart. Il y a dérive dès qu'une colonne dépasse 0,2 : c'est le cas seulement pour lot_3 (age 0,346, balance 0,353, campaign 0,281).

3. On ne juge pas le nouveau modèle sur tout lot_3 car il a appris sur une moitié de lot_3. Le juger dessus reviendrait à lui faire passer un examen dont il connaît une partie des réponses : son coût serait trop optimiste, et la comparaison avec l'ancien modèle ne serait pas équitable. On garde donc une moitié de lot_3 qu'aucun des deux modèles n'a vue.

5. Étape ③ : on compare deux modèles hgb. L'ancien a appris sur l'historique seul (le modèle en production). Le nouveau a appris sur l'historique, plus lot_1, lot_2 et une moitié de lot_3. Les deux sont jugés sur les mêmes clients : l'autre moitié de lot_3, jamais vue, avec le coût métier au seuil 0,1. Le nouveau devient @champion seulement s'il coûte moins cher ; sinon il reste @challenger. Ici : ancien 43 100 €, nouveau 17 140 €, donc le nouveau devient @champion.

6. Non : build_pipeline("hgb") utilise les réglages par défaut (learning_rate = 0.1), pas ceux trouvés au TP 3 (learning_rate = 0.05, max_depth = None). Refaire la recherche à chaque réentraînement coûterait beaucoup de temps. On peut garder les meilleurs réglages connus en les passant à build_pipeline, et refaire la recherche de temps en temps, ou quand les performances baissent nettement.

## API de prédiction (séance 5)

1. On charge le modèle dans lifespan car il est lu une seule fois, au démarrage du serveur. Au début de predict, il serait relu depuis le disque à chaque requête : chaque réponse prendrait beaucoup plus de temps, pour un modèle qui ne change pas.

2. Pour "job": "pilote", le 422 est préférable car le métier n'existe pas dans les données d'entraînement : le pipeline l'aurait ignoré (OneHotEncoder avec handle_unknown="ignore") et aurait donné une probabilité qui a l'air normale mais qui ne veut rien dire. L'erreur prévient tout de suite l'application du conseiller que la demande est fausse, au lieu de lui renvoyer une réponse trompeuse.

3. test_api.py tourne dans la CI car il n'utilise ni le registre MLflow ni data/ : la fixture entraîne un petit modèle sur l'échantillon tests/data/bank_sample.csv (qui est dans Git), l'enregistre au même format (model.skops) dans un dossier temporaire, et l'API est branchée sur ce dossier. On teste le code de l'API, pas le vrai champion.

## Gunicorn (séance 5)

1. Avec -w 4, il y a 4 copies du modèle en mémoire : chaque worker est un processus Python complet qui charge son propre modèle au démarrage (lifespan). Avec un modèle de 2 Go, il faudrait 8 Go de mémoire rien que pour les modèles : un ordinateur portable serait saturé, le système ralentirait ou les workers planteraient. Il faudrait alors moins de workers, ou une machine avec plus de mémoire.

2. Notre machine a 8 cœurs, donc la règle « 2 × cœurs + 1 » donne 2 × 8 + 1 = 17 workers. En pratique, la mémoire limite ce nombre : 17 workers, c'est 17 copies du modèle.
