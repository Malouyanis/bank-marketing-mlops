"""Compare le dernier lot arrivé à l'historique : y a-t-il une dérive ?"""

import json
import os

import numpy as np
import pandas as pd

from mlops_projet.data.lots import HISTORIQUE, LOTS

COLONNES = ["age", "balance", "campaign"]
SEUIL_PSI = 0.2


def psi(reference: pd.Series, nouveau: pd.Series, n_bins: int = 10) -> float:
    """Population Stability Index : 0 = même distribution ; > 0.2 = dérive."""
    bornes = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    p_ref = np.histogram(reference, bornes)[0] / len(reference)
    p_new = np.histogram(nouveau, bornes)[0] / len(nouveau)
    p_ref, p_new = np.clip(p_ref, 1e-4, None), np.clip(p_new, 1e-4, None)
    return float(np.sum((p_new - p_ref) * np.log(p_new / p_ref)))


def main() -> None:
    lots = sorted(LOTS.glob("lot_*.parquet"))
    if not lots:
        print("Aucun lot arrivé.")
        derive = False
    else:
        historique, lot = pd.read_parquet(HISTORIQUE), pd.read_parquet(lots[-1])
        valeurs = {c: round(psi(historique[c], lot[c]), 3) for c in COLONNES}
        derive = max(valeurs.values()) > SEUIL_PSI
        verdict = "DÉRIVE" if derive else "pas de dérive"
        print(f"{lots[-1].name} : PSI {valeurs} → {verdict}")
        with open("rapport_derive.json", "w") as f:
            json.dump({"lot": lots[-1].name, "psi": valeurs, "derive": derive}, f)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"derive={str(derive).lower()}\n")


if __name__ == "__main__":
    main()
