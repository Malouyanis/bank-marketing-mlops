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
