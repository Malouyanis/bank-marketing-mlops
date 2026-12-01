from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

NUMERIQUES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "deja_contacte",
    "solde_negatif",
    "nb_contacts_total",
    "a_un_credit",
]
CATEGORIELLES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
    "tranche_age",
]
TAUX_MOIS = ["month"]

MODELES = ["logreg", "hgb", "rf", "knn"]
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def build_preprocessing(scaler: str = "standard") -> ColumnTransformer:
    """Préparation des colonnes : apprise sur le train seulement (au fit)."""
    if scaler not in SCALERS:
        raise ValueError(f"Normalisation inconnue : {scaler}")
    plis = StratifiedKFold(5, shuffle=True, random_state=42)
    return ColumnTransformer(
        [
            ("numeriques", SCALERS[scaler](), NUMERIQUES),
            ("categorielles", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
            ("taux_mois", TargetEncoder(cv=plis), TAUX_MOIS),
        ]
    )


def build_pipeline(model: str = "logreg", scaler: str = "standard", **params) -> Pipeline:
    if model == "logreg":
        classifier = LogisticRegression(max_iter=1000, **params)
    elif model == "hgb":
        classifier = HistGradientBoostingClassifier(random_state=42, **params)
    elif model == "rf":
        classifier = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1, **params
        )
    elif model == "knn":
        classifier = KNeighborsClassifier(n_neighbors=50, **params)
    else:
        raise ValueError(f"Modèle inconnu : {model}")
    return Pipeline([("preparation", build_preprocessing(scaler)), ("modele", classifier)])
