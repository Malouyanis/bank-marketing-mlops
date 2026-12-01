import argparse

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.data.split import charger_et_decouper
from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline

GRILLES = {
    "logreg": {"modele__C": [0.01, 0.1, 1.0]},
    "hgb": {"modele__learning_rate": [0.05, 0.1], "modele__max_depth": [3, None]},
    "rf": {"modele__max_depth": [10, None], "modele__min_samples_leaf": [1, 5]},
    "knn": {"modele__n_neighbors": [25, 50, 100]},
}


def rechercher(model: str, scaler: str, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Cherche le meilleur réglage du modèle par validation croisée sur X, y."""
    recherche = GridSearchCV(
        build_pipeline(model, scaler),
        GRILLES[model],
        scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    return recherche.fit(X, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    args = parser.parse_args()

    X_train, X_val, X_test, y_train, y_val, y_test = charger_et_decouper()
    recherche = rechercher(args.model, args.scaler, X_train, y_train)

    resultats = recherche.cv_results_
    for params, score in zip(resultats["params"], resultats["mean_test_score"], strict=True):
        print(f"{params} : {score:.3f}")
    print(f"{args.model}-{args.scaler} meilleur réglage : {recherche.best_params_}")
    print(f"PR AUC (CV) = {recherche.best_score_:.3f}")


if __name__ == "__main__":
    main()
