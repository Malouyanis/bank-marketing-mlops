"""Simule l'arrivée de nouvelles données : bank-full.csv est rangé par date.

Usage : uv run python -m mlops_projet.data.lots
"""

from pathlib import Path

from mlops_projet.data.load import load_bank_data

HISTORIQUE = Path("donnees/historique.parquet")
LOTS = Path("donnees/lots")
A_VENIR = Path("lots_a_venir")
BORNES = [30_000, 35_000, 40_000, 45_211]


def main() -> None:
    df = load_bank_data()
    for dossier in (HISTORIQUE.parent, LOTS, A_VENIR):
        dossier.mkdir(parents=True, exist_ok=True)
    df.iloc[: BORNES[0]].to_parquet(HISTORIQUE)
    for k in range(3):
        df.iloc[BORNES[k] : BORNES[k + 1]].to_parquet(A_VENIR / f"lot_{k + 1}.parquet")
    print(f"historique : {BORNES[0]} clients ; 3 lots dans {A_VENIR}/")


if __name__ == "__main__":
    main()
