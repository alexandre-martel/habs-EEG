"""Identification biométrique inter-séances à partir des signatures respiratoires.

Question : à partir de la signature respiratoire de la séance 1 (enrôlement) d'une
personne, la retrouve-t-on parmi toutes les personnes lors de sa séance 2 (test) ?

Entrée : signatures_seances.csv (produit par resp_segmentation.py --mode extraction).

Protocole (sans fuite d'information) :
  - galerie = séance de rang 1 de chaque participant ; sondes = séance de rang 2 ;
  - standardisation robuste (médiane, écart interquartile) apprise sur les séances
    de rang 1 SEULEMENT, puis appliquée aux deux ;
  - valeurs manquantes remplacées par la médiane des séances de rang 1 (soit 0 après
    standardisation) ;
  - jeux de caractéristiques DÉCLARÉS À L'AVANCE (aucune sélection sur les résultats) ;
  - comparaison par distance euclidienne, sans apprentissage : chaque sonde est
    attribuée au participant de la galerie le plus proche.

Mesures : identification top-1 / top-5 / top-10 (hasard = 1/N, 5/N, 10/N), rang médian
de la bonne personne, test de permutation, vérification (AUC et taux d'égale erreur,
EER), et pour chaque caractéristique seule : reproductibilité entre séances (ICC) et
pouvoir discriminant (AUC même personne / personnes différentes).

Usage :
    python resp_identification.py --signatures ..\\data\\extraction\\signatures_seances.csv --out ..\\data\\identification
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm

DUREES = ["Ti_med", "Te_med", "Ttot_med", "Ti_Ttot_med"]
PAUSE = ["Tpause_med", "Te_actif_med"]
FORME = ["pente_insp_exp_med"] + [f"harm{h}_amp_rel" for h in range(2, 7)] + \
        [f"harm{h}_{t}" for h in range(2, 7) for t in ("cos", "sin")]
VARIAB = ["Ti_iqr", "Te_iqr", "Ttot_iqr", "Ti_Ttot_iqr", "Tpause_iqr", "Ttot_cv", "amp_cv", "Ttot_autocorr1"]
JEUX = {
    "A. Benchetrit : Ti, Te, Ttot, Ti/Ttot": DUREES,
    "B. A + pause et expiration active": DUREES + PAUSE,
    "C. Forme du cycle seule": FORME,
    "D. B + forme du cycle": DUREES + PAUSE + FORME,
    "E. D + variabilité entre cycles": DUREES + PAUSE + FORME + VARIAB,
}
N_PERM = 1000
SEED = 0


def charger(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path)
    for h in range(2, 7):                       # une phase est un angle : on la code par cos et sin
        s[f"harm{h}_cos"] = np.cos(s[f"harm{h}_phase_rel"])
        s[f"harm{h}_sin"] = np.sin(s[f"harm{h}_phase_rel"])
    return s


def standardiser(g: pd.DataFrame, p: pd.DataFrame, cols: list[str]):
    """Médiane et écart interquartile appris sur la galerie (rang 1) uniquement."""
    med = g[cols].median()
    iqr = (g[cols].quantile(.75) - g[cols].quantile(.25)).replace(0, 1)
    zg = ((g[cols] - med) / iqr).fillna(0).to_numpy()
    zp = ((p[cols] - med) / iqr).fillna(0).to_numpy()
    return zg, zp


def rangs(D: np.ndarray) -> np.ndarray:
    """Rang (1 = premier) de la bonne personne pour chaque sonde ; sonde i <-> galerie i."""
    vrai = np.diag(D)[:, None]
    return 1 + (D < vrai).sum(axis=1)


def eer(gen: np.ndarray, imp: np.ndarray) -> float:
    seuils = np.quantile(np.r_[gen, imp], np.linspace(0, 1, 2001))
    frr = np.array([(gen > t).mean() for t in seuils])
    far = np.array([(imp <= t).mean() for t in seuils])
    k = np.argmin(np.abs(frr - far))
    return float((frr[k] + far[k]) / 2)


def auc(gen: np.ndarray, imp: np.ndarray) -> float:
    """Probabilité qu'une paire « même personne » soit plus proche qu'une paire « personnes différentes »."""
    r = pd.Series(np.r_[gen, imp]).rank().to_numpy()
    return float(1 - (r[:len(gen)].sum() - len(gen) * (len(gen) + 1) / 2) / (len(gen) * len(imp)))


def wilson(k: int, n: int) -> tuple[float, float]:
    z = norm.ppf(.975); p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def evaluer(g, p, cols, rng):
    zg, zp = standardiser(g, p, cols)
    D = cdist(zp, zg)
    r = rangs(D)
    n = len(r)
    gen, imp = np.diag(D), D[~np.eye(n, dtype=bool)]
    top1 = int((r == 1).sum())
    perm = np.array([(rangs(D[:, rng.permutation(n)]) == 1).sum() for _ in range(N_PERM)])
    lo, hi = wilson(top1, n)
    return {"n": n, "n_caracteristiques": len(cols), "top1": top1 / n, "top1_IC95_bas": lo, "top1_IC95_haut": hi,
            "top5": (r <= 5).mean(), "top10": (r <= 10).mean(), "rang_median": float(np.median(r)),
            "hasard_top1": 1 / n, "hasard_top5": 5 / n, "p_permutation": (1 + (perm >= top1).sum()) / (1 + N_PERM),
            "AUC_verification": auc(gen, imp), "EER": eer(gen, imp)}, r, gen, imp


def icc(a: np.ndarray, b: np.ndarray) -> float:
    """ICC(3,1) : cohérence entre deux séances (1 = parfaitement reproductible, 0 = pas plus que le hasard)."""
    m = np.c_[a, b]
    m = m[~np.isnan(m).any(axis=1)]
    n, k = m.shape
    gm = m.mean()
    msr = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    mse = (((m - m.mean(1, keepdims=True) - m.mean(0) + gm) ** 2).sum()) / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signatures", default="../data/extraction/signatures_seances.csv")
    ap.add_argument("--out", default="../data/identification")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    s = charger(Path(a.signatures))
    g = s[s.rang_seance == 1].set_index("participant").sort_index()
    p = s[s.rang_seance == 2].set_index("participant").sort_index()
    communs = g.index.intersection(p.index)
    g, p = g.loc[communs], p.loc[communs]
    fiables = communs[(g.signature_fiable.astype(bool) & p.signature_fiable.astype(bool)).to_numpy()]

    lignes, cmc = [], {}
    for sous, ids in [("tous", communs), ("deux séances fiables (>= 5 cycles)", fiables)]:
        for nom, cols in JEUX.items():
            res, r, gen, imp = evaluer(g.loc[ids], p.loc[ids], cols, rng)
            lignes.append({"population": sous, "jeu": nom, **res})
            if sous == "tous":
                cmc[nom] = r
                if nom.startswith("D."):
                    dist_E = (gen, imp)
    table = pd.DataFrame(lignes)
    table.round(4).to_csv(out / "identification_resultats.csv", index=False)

    # caractéristiques une par une : reproductibilité (ICC) et pouvoir discriminant (AUC)
    feat = []
    for col in sorted(set(sum(JEUX.values(), []))):
        zg, zp = standardiser(g, p, [col])
        D = np.abs(zp - zg.T)
        feat.append({"caracteristique": col, "ICC_seance1_vs_2": icc(g[col].to_numpy(float), p[col].to_numpy(float)),
                     "spearman_seance1_vs_2": float(g[col].corr(p[col], method="spearman")),
                     "AUC_meme_vs_autre": auc(np.diag(D), D[~np.eye(len(D), dtype=bool)])})
    feat = pd.DataFrame(feat).sort_values("spearman_seance1_vs_2", ascending=False)
    feat.round(3).to_csv(out / "caracteristiques_reproductibilite.csv", index=False)

    figures(table, cmc, dist_E, feat, out)
    pd.set_option("display.width", 200)
    print(table[["population", "jeu", "n", "top1", "top1_IC95_bas", "top1_IC95_haut", "top5", "top10",
                 "rang_median", "hasard_top1", "p_permutation", "AUC_verification", "EER"]].round(3).to_string(index=False))
    print("\nCaractéristiques (ICC entre séances, AUC même personne vs autre) :")
    print(feat.round(2).to_string(index=False))


def figures(table, cmc, dist, feat, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    n = len(next(iter(cmc.values())))
    k = np.arange(1, n + 1)
    for nom, r in cmc.items():
        axs[0].plot(k, [(r <= i).mean() for i in k], label=nom)
    axs[0].plot(k, k / n, "k--", label="hasard")
    axs[0].set_xscale("log"); axs[0].set_xlabel("rang k (log)"); axs[0].set_ylabel("part des personnes retrouvées dans les k premiers")
    axs[0].set_title(f"Identification séance 1 → séance 2 ({n} personnes)"); axs[0].legend(fontsize=7)
    gen, imp = dist
    bins = np.logspace(np.log10(min(gen.min(), imp.min())), np.log10(max(gen.max(), imp.max())), 50)
    axs[1].hist(imp, bins=bins, density=True, alpha=.6, color="0.6", label="personnes différentes")
    axs[1].hist(gen, bins=bins, density=True, alpha=.6, color="C3", label="même personne")
    axs[1].set_xscale("log"); axs[1].set_xlabel("distance entre signatures (jeu D, échelle log)"); axs[1].legend()
    axs[1].set_title("Distances : même personne vs personnes différentes")
    f = feat.sort_values("spearman_seance1_vs_2")
    axs[2].barh(f.caracteristique, f.spearman_seance1_vs_2, color="C0")
    axs[2].axvline(.5, color="k", ls=":", lw=.8); axs[2].tick_params(axis="y", labelsize=7)
    axs[2].set_xlabel("corrélation de rangs (Spearman) séance 1 vs séance 2")
    axs[2].set_title("Reproductibilité de chaque caractéristique")
    fig.tight_layout(); fig.savefig(out / "identification.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
