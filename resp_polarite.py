"""Validation visuelle de la polarité du signal respiratoire (ceinture thoracique).

Condition analysée : repos, YEUX FERMÉS uniquement (marqueurs 10004 -> 10005 du BDF),
en retirant les 3 premières secondes du bloc. Les yeux ouverts, la transition et
l'eye-tracking ne sont pas utilisés pour les mesures.

Le script NE MODIFIE PAS les données : il lit les BDF PREPROCESSED et écrit
uniquement des figures et des CSV dans le dossier de sortie.

Usage (depuis le dossier habs-EEG, venv actif) :
    python resp_polarite.py --data ../data --sessions sessions_polarite.csv --out ../data/polarite
    python resp_polarite.py ... --sensibilite      # analyse de sensibilité des seuils (étape suivante)

Sorties dans --out :
    seance_<P>_jour<d>.png   une figure détaillée par séance
    synthese_polarite.png    comparaison des 20 séances
    synthese_polarite.csv    indicateurs de polarité par séance
    sensibilite_seuils.csv   (seulement avec --sensibilite)
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, find_peaks, sosfiltfilt, welch  # noqa: E402
from scipy.stats import skew  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

# ── Paramètres (documentés, identiques pour toutes les séances) ───────────────
PARAMS = {
    "canal": "Resp",                 # cherché par son nom, jamais par sa position
    "source": "PREPROCESSED",
    "marqueur_debut": "10004",       # début du bloc yeux fermés
    "marqueur_fin": "10005",         # fin du bloc yeux fermés
    "exclusion_debut_s": 3.0,        # secondes retirées au début du bloc
    "exclusion_fin_s": 5.0,          # secondes retirées à la fin : la fin du bloc est la fin du fichier,
                                     # le filtre y est déformé (erreur réelle < 1 % au-delà de 5 s, testé)
    "bande_detection_hz": (0.05, 0.8),
    "bande_mesure_hz": (0.05, 3.0),
    "ordre_filtre": 2,               # Butterworth, appliqué aller-retour (phase nulle)
    "padding_s": 20.0,               # miroir ajouté aux bords avant filtrage
    "distance_min_frac_T0": 0.5,     # distance mini entre extrema = 0.5 x période dominante
    "distance_min_s": 1.0,
    "proeminence_frac": 0.25,        # x amplitude crête-à-creux médiane
    "fenetre_affinage_s": 0.25,      # recherche de l'extremum exact sur le signal de mesure
    "seuil_phase": 0.10,             # 10 % de l'amplitude du cycle
    "plateau_frac": 0.15,            # zone « plateau » = 15 % haut / bas du cycle
    "ttot_bornes_s": (1.5, 15.0),
    "amp_bornes_rel": (0.3, 3.0),
    "seuils_sensibilite": (0.05, 0.10, 0.15, 0.20),
    "test_bord_tolerance": 0.05,     # erreur de filtrage max tolérée en fin de fenêtre (x amplitude médiane)
}


# ── Filtrage ─────────────────────────────────────────────────────────────────
def filtre(x: np.ndarray, fs: float, bande: tuple, padtype: str = "even") -> np.ndarray:
    """Passe-bande Butterworth à phase nulle, avec un padding miroir de PARAMS['padding_s']."""
    sos = butter(PARAMS["ordre_filtre"], bande, "bandpass", fs=fs, output="sos")
    padlen = min(int(PARAMS["padding_s"] * fs), len(x) - 1)
    return sosfiltfilt(sos, x, padtype=padtype, padlen=padlen)


# ── Lecture d'une séance ─────────────────────────────────────────────────────
def lire_seance(data: Path, participant: str, jour: int) -> dict:
    bdf = data / PARAMS["source"] / participant / f"{participant}_day-{jour}_task-resting-state_multimodal.bdf"
    raw, df, ch = load_bdf(bdf)
    fs = float(raw.info["sfreq"])
    if PARAMS["canal"] not in df.columns:
        raise ValueError(f"canal {PARAMS['canal']} absent")
    unite = ch.set_index("bdf_label").loc[PARAMS["canal"], "header_unit"]
    marqueurs = {str(a["description"]): float(a["onset"]) for a in raw.annotations}
    if PARAMS["marqueur_debut"] not in marqueurs:
        raise ValueError(f"marqueur {PARAMS['marqueur_debut']} absent : {sorted(marqueurs)}")
    debut = marqueurs[PARAMS["marqueur_debut"]] + PARAMS["exclusion_debut_s"]
    fin = min(marqueurs.get(PARAMS["marqueur_fin"], df.time_s.iloc[-1]), df.time_s.iloc[-1]) - PARAMS["exclusion_fin_s"]
    return {"x": df[PARAMS["canal"]].to_numpy(dtype=float).copy(), "t": df.time_s.to_numpy(),
            "fs": fs, "unite": unite, "debut": debut, "fin": fin, "marqueurs": marqueurs}


# ── Détection des cycles (même jeu d'extrema pour les deux polarités) ────────
def extrema(det: np.ndarray, mes: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Creux et pics alternés. Détection sur `det`, position exacte affinée sur `mes`."""
    f, p = welch(det - det.mean(), fs=fs, nperseg=min(len(det), int(60 * fs)))
    zone = (f >= 0.1) & (f <= 0.7)
    t0 = 1 / f[zone][np.argmax(p[zone])]
    dist = int(max(PARAMS["distance_min_frac_T0"] * t0, PARAMS["distance_min_s"]) * fs)
    prom = PARAMS["proeminence_frac"] * (np.percentile(det, 95) - np.percentile(det, 5))
    pics, _ = find_peaks(det, distance=dist, prominence=prom)
    creux, _ = find_peaks(-det, distance=dist, prominence=prom)
    # alternance stricte : si deux extrema de même type se suivent, on garde le plus extrême
    ev = sorted([(i, 1) for i in pics] + [(i, -1) for i in creux])
    garde = []
    for i, s in ev:
        if garde and garde[-1][1] == s:
            if s * det[i] > s * det[garde[-1][0]]:
                garde[-1] = (i, s)
        else:
            garde.append((i, s))
    w = int(PARAMS["fenetre_affinage_s"] * fs)
    affine = []
    for i, s in garde:
        a, b = max(i - w, 0), min(i + w + 1, len(mes))
        affine.append((a + (np.argmax(mes[a:b]) if s > 0 else np.argmin(mes[a:b])), s))
    return (np.array([i for i, s in affine if s > 0]), np.array([i for i, s in affine if s < 0]), t0)


def cycles(y: np.ndarray, hauts: np.ndarray, bas: np.ndarray, fs: float, seuil: float) -> pd.DataFrame:
    """Cycles sous l'hypothèse « l'inspiration fait MONTER y ».

    cycle = bas_i -> haut -> bas_{i+1}
      début inspiration  = dernier point où y <= bas_i + seuil x amplitude, avant le haut
      fin inspiration    = le haut
      fin expiration     = premier point où y <= bas_{i+1} + seuil x amplitude, après le haut
      début inspiration suivante = calculé de la même façon sur le cycle suivant
    """
    lignes = []
    for b0, b1 in zip(bas[:-1], bas[1:]):
        h = hauts[(hauts > b0) & (hauts < b1)]
        if len(h) != 1:
            continue
        h = h[0]
        amp = y[h] - y[b0]
        montee = np.where(y[b0:h] <= y[b0] + seuil * amp)[0]
        descente = np.where(y[h:b1] <= y[b1] + seuil * (y[h] - y[b1]))[0]
        if amp <= 0 or len(montee) == 0 or len(descente) == 0:
            continue
        lignes.append({"bas": b0, "haut": h, "bas_suiv": b1, "debut_insp": b0 + montee[-1],
                       "fin_exp": h + descente[0], "amplitude": amp})
    c = pd.DataFrame(lignes)
    if c.empty:
        return c
    # le cycle suivant doit commencer exactement là où celui-ci finit (sinon cycle incomplet)
    consecutif = c["bas"].shift(-1) == c["bas_suiv"]
    c["debut_insp_suiv"] = c["debut_insp"].shift(-1)
    c = c[consecutif].astype({"debut_insp_suiv": int}).copy()
    c["Ti"] = (c.haut - c.debut_insp) / fs
    c["Te"] = (c.debut_insp_suiv - c.haut) / fs
    c["Ttot"] = c.Ti + c.Te
    c["Ti_Ttot"] = c.Ti / c.Ttot
    c["Tpause"] = (c.debut_insp_suiv - c.fin_exp).clip(lower=0) / fs
    c["amp_rel"] = c.amplitude / c.amplitude.median()
    lo, hi = PARAMS["ttot_bornes_s"]
    alo, ahi = PARAMS["amp_bornes_rel"]
    c["valide"] = c.Ttot.between(lo, hi) & c.amp_rel.between(alo, ahi)
    return c


def plateaux(y: np.ndarray, hauts: np.ndarray, bas: np.ndarray) -> tuple[float, float]:
    """Fraction du temps passée près du haut et près du bas de chaque oscillation (signal brut)."""
    near_hi = near_lo = total = 0
    for b0, b1 in zip(bas[:-1], bas[1:]):
        h = hauts[(hauts > b0) & (hauts < b1)]
        if len(h) != 1:
            continue
        seg = y[b0:b1]
        lo, hi = min(y[b0], y[b1]), y[h[0]]
        a = hi - lo
        near_hi += np.sum(seg >= hi - PARAMS["plateau_frac"] * a)
        near_lo += np.sum(seg <= lo + PARAMS["plateau_frac"] * a)
        total += len(seg)
    return near_hi / max(total, 1), near_lo / max(total, 1)


# ── Analyse d'une séance ─────────────────────────────────────────────────────
def analyser(s: dict) -> dict:
    fs, t = s["fs"], s["t"]
    x = s["x"] - np.median(s["x"])
    det_full = filtre(x, fs, PARAMS["bande_detection_hz"])
    mes_full = filtre(x, fs, PARAMS["bande_mesure_hz"])
    fen = (t >= s["debut"]) & (t <= s["fin"])
    det, mes, xw, tw = det_full[fen], mes_full[fen], x[fen], t[fen] - s["debut"]
    hauts, bas, t0 = extrema(det, mes, fs)
    amp_ref = np.median(mes[hauts]) - np.median(mes[bas]) if len(hauts) and len(bas) else np.ptp(mes)
    # contrôle des bords : on simule une fin de fichier 10 s plus tôt et on mesure, aux mêmes
    # distances du bord que notre fenêtre, l'écart avec le signal filtré sur le fichier complet.
    L = len(x) - int(10 * fs)
    tronque = filtre(x[:L], fs, PARAMS["bande_detection_hz"])
    a, b = L - int((PARAMS["exclusion_fin_s"] + 3) * fs), L - int(PARAMS["exclusion_fin_s"] * fs)
    ecart_fin = float(np.abs(tronque[a:b] - det_full[a:b]).max() / amp_ref)
    marge_debut = s["debut"] - t[0]          # distance entre le début de la fenêtre et le début du fichier

    res = {"fs": fs, "t0_s": t0, "amp_ref": amp_ref, "tw": tw, "xw": xw, "det": det, "mes": mes,
           "hauts": hauts, "bas": bas, "duree_s": tw[-1] if len(tw) else 0,
           "marge_debut_s": float(marge_debut), "ecart_bord_fin": ecart_fin,
           "skew_brut": float(skew(det))}
    # mêmes extrema, rôles échangés selon la polarité
    res["cyc_non_inv"] = cycles(mes, hauts, bas, fs, PARAMS["seuil_phase"])   # inspiration = montée du brut
    res["cyc_inv"] = cycles(-mes, bas, hauts, fs, PARAMS["seuil_phase"])      # inspiration = descente du brut
    res["plateau_haut"], res["plateau_bas"] = plateaux(mes, hauts, bas)
    # contexte (hors analyse) : sens de la plus grande excursion pendant la transition yeux ouverts -> fermés
    m = s["marqueurs"]
    if "10003" in m and "10004" in m:
        tr = (t >= m["10003"]) & (t <= m["10004"] + PARAMS["exclusion_debut_s"])
        seg = det_full[tr]
        res["soupir_transition"] = "bas" if abs(seg.min()) > abs(seg.max()) else "haut"
        res["soupir_rapport"] = float(max(abs(seg.min()), abs(seg.max())) / amp_ref)
    else:
        res["soupir_transition"], res["soupir_rapport"] = "?", np.nan
    return res


def indicateurs(r: dict) -> dict:
    """Trois indices, chacun « inv » (inspiration vers le bas), « non_inv » ou « neutre »."""
    vi, vn = r["cyc_inv"], r["cyc_non_inv"]
    ti_inv = vi.loc[vi.valide, "Ti_Ttot"].median() if not vi.empty else np.nan
    ti_non = vn.loc[vn.valide, "Ti_Ttot"].median() if not vn.empty else np.nan
    # 1. Ti/Ttot : au repos, l'inspiration est la phase la plus courte (Ti/Ttot < 0.5)
    if np.isnan(ti_inv) or abs(ti_inv - ti_non) < 0.06:
        i1 = "neutre"
    else:
        i1 = "inv" if ti_inv < ti_non else "non_inv"
    # 2. Plateau : la pause se situe en fin d'expiration
    d = r["plateau_haut"] - r["plateau_bas"]
    i2 = "neutre" if abs(d) < 0.05 else ("inv" if d > 0 else "non_inv")   # plateau en haut du brut -> inv
    # 3. Asymétrie : les grandes inspirations étirent le signal du côté de l'inspiration
    i3 = "neutre" if abs(r["skew_brut"]) < 0.2 else ("inv" if r["skew_brut"] < 0 else "non_inv")
    votes = [i1, i2, i3]
    n_inv, n_non = votes.count("inv"), votes.count("non_inv")
    if n_inv >= 2 and n_non == 0:
        lecture = "cohérent avec inversion"
    elif n_non >= 2 and n_inv == 0:
        lecture = "cohérent avec non-inversion"
    else:
        lecture = "indéterminé"
    return {"TiTtot_si_inv": ti_inv, "TiTtot_si_non_inv": ti_non, "indice_Ti": i1,
            "plateau_haut": r["plateau_haut"], "plateau_bas": r["plateau_bas"], "indice_plateau": i2,
            "asymetrie": r["skew_brut"], "indice_asymetrie": i3, "lecture_automatique": lecture,
            "soupir_transition_contexte": r["soupir_transition"], "soupir_rapport": r["soupir_rapport"]}


# ── Figures ──────────────────────────────────────────────────────────────────
COUL = {"insp": "#4C72B0", "exp": "#DD8452", "pause": "#9A9A9A"}
X_MAX = 60  # même échelle temporelle pour toutes les séances


def cycle_moyen(y: np.ndarray, c: pd.DataFrame, n: int = 100) -> np.ndarray:
    """Forme moyenne d'un cycle (début d'inspiration -> début suivant), normalisée 0-1."""
    formes = []
    for _, k in c[c.valide].iterrows():
        seg = y[int(k.debut_insp):int(k.debut_insp_suiv) + 1]
        if len(seg) < 10:
            continue
        seg = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)
        formes.append((seg - seg.min()) / np.ptp(seg))
    return np.mean(formes, axis=0) if formes else np.full(n, np.nan)


def figure_seance(nom: str, s: dict, r: dict, ind: dict, out: Path) -> None:
    fs, tw, a = r["fs"], r["tw"], r["amp_ref"]
    fig = plt.figure(figsize=(15, 13))
    g = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1.2, 1.3])
    # A. contexte
    ax = fig.add_subplot(g[0, :])
    x = s["x"] - np.median(s["x"])
    ax.plot(s["t"], x / a, lw=.5, color="0.4")
    ax.axvspan(s["debut"], s["fin"], color="#C8E6C9", alpha=.5, label="fenêtre analysée (yeux fermés, -3 s début, -5 s fin)")
    for k, v in s["marqueurs"].items():
        ax.axvline(v, ls="--", color="k", lw=.7)
        ax.text(v, ax.get_ylim()[1], k, fontsize=7, va="top")
    ax.set_xlim(0, 100)
    ax.set_title("A. Contexte : enregistrement de repos complet (non analysé hors zone verte)", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_ylabel("× amp. méd.")
    # B. brut, échelle propre
    ax = fig.add_subplot(g[1, :])
    ax.plot(tw, r["xw"], lw=.5, color="0.3")
    ax.set_xlim(0, X_MAX)
    ax.set_ylabel(f"brut ({s['unite']})")
    ax.set_title("B. Signal PREPROCESSED brut (centré, échelle propre à la séance)", fontsize=9, loc="left")
    # C. filtré détection, polarité d'origine, échelle commune
    ax = fig.add_subplot(g[2, :])
    ax.plot(tw, r["det"] / a, lw=1, color="C0")
    ax.plot(tw[r["hauts"]], r["det"][r["hauts"]] / a, "r^", ms=5, label="maxima")
    ax.plot(tw[r["bas"]], r["det"][r["bas"]] / a, "gv", ms=5, label="minima")
    ax.set_xlim(0, X_MAX); ax.set_ylim(-1.5, 1.5)
    ax.set_ylabel("× amp. méd."); ax.legend(fontsize=7, loc="lower right", ncol=2)
    ax.set_title(f"C. Filtré {PARAMS['bande_detection_hz']} Hz, polarité d'origine", fontsize=9, loc="left")
    # D. inversé + phases
    ax = fig.add_subplot(g[3, :])
    y = -r["mes"] / a
    ax.plot(tw, y, lw=1, color="k")
    for _, k in r["cyc_inv"].iterrows():
        alpha = .35 if k.valide else .08
        ax.axvspan(tw[int(k.debut_insp)], tw[int(k.haut)], color=COUL["insp"], alpha=alpha, lw=0)
        ax.axvspan(tw[int(k.haut)], tw[int(k.fin_exp)], color=COUL["exp"], alpha=alpha, lw=0)
        ax.axvspan(tw[int(k.fin_exp)], tw[int(k.debut_insp_suiv)], color=COUL["pause"], alpha=alpha, lw=0)
        ax.plot(tw[int(k.debut_insp)], y[int(k.debut_insp)], "o", color=COUL["insp"], ms=4)
        ax.plot(tw[int(k.haut)], y[int(k.haut)], "^", color="k", ms=4)
        ax.plot(tw[int(k.fin_exp)], y[int(k.fin_exp)], "s", color=COUL["exp"], ms=4)
    ax.set_xlim(0, X_MAX); ax.set_ylim(-1.5, 1.5); ax.set_ylabel("× amp. méd.")
    ax.set_title(f"D. Signal de mesure {PARAMS['bande_mesure_hz']} Hz INVERSÉ (hypothèse : inspiration = montée). "
                 "Bleu = inspiration, orange = expiration active, gris = pause ; ● début insp., ▲ fin insp., "
                 "■ fin expiration ; cycles pâles = exclus", fontsize=8, loc="left")
    ax.set_xlabel("temps depuis le début de la fenêtre (s)")
    # E. formes moyennes sous les deux hypothèses + tableau
    for j, (titre, yy, c) in enumerate([("Cycle moyen si INVERSION", -r["mes"], r["cyc_inv"]),
                                         ("Cycle moyen si PAS d'inversion", r["mes"], r["cyc_non_inv"])]):
        ax = fig.add_subplot(g[4, j])
        f = cycle_moyen(yy, c)
        ax.plot(np.linspace(0, 1, len(f)), f, color="k")
        tit = c.loc[c.valide, "Ti_Ttot"].median() if not c.empty else np.nan
        ax.axvline(tit, color=COUL["insp"], ls="--", label=f"Ti/Ttot méd. = {tit:.2f}")
        ax.set_title(titre, fontsize=9); ax.set_xlabel("fraction du cycle (début insp. → début suivant)")
        ax.legend(fontsize=7); ax.set_ylim(-.05, 1.05)
    ax = fig.add_subplot(g[4, 2]); ax.axis("off")
    nv = int(r["cyc_inv"].valide.sum()) if not r["cyc_inv"].empty else 0
    txt = (f"Durée analysée : {r['duree_s']:.0f} s | période dominante : {r['t0_s']:.1f} s\n"
           f"Cycles valides (si inversion) : {nv}\n\n"
           f"1. Ti/Ttot  inv {ind['TiTtot_si_inv']:.2f} | non inv {ind['TiTtot_si_non_inv']:.2f}  → {ind['indice_Ti']}\n"
           f"2. Plateau  haut {ind['plateau_haut']:.2f} | bas {ind['plateau_bas']:.2f}  → {ind['indice_plateau']}\n"
           f"3. Asymétrie {ind['asymetrie']:+.2f}  → {ind['indice_asymetrie']}\n\n"
           f"Lecture automatique : {ind['lecture_automatique']}\n"
           f"(contexte hors analyse) grande excursion transition : {ind['soupir_transition_contexte']} "
           f"({ind['soupir_rapport']:.1f}× amp.)\n\n"
           f"Bords : début de fenêtre à {r['marge_debut_s']:.0f} s du début du fichier ;\n"
           f"erreur de filtrage estimée en fin de fenêtre : {100 * r['ecart_bord_fin']:.1f} % de l'amplitude")
    ax.text(0, 1, txt, va="top", fontsize=8, family="monospace")
    fig.suptitle(f"{nom} — repos yeux fermés", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"seance_{nom}.png", dpi=90)
    plt.close(fig)


def figure_synthese(res: dict, table: pd.DataFrame, out: Path) -> None:
    n = len(res)
    fig = plt.figure(figsize=(16, 2 + 1.1 * n))
    g = fig.add_gridspec(n, 3, width_ratios=[3, 1, 1])
    for i, (nom, r) in enumerate(res.items()):
        ax = fig.add_subplot(g[i, 0])
        y = -r["mes"] / r["amp_ref"]
        ax.plot(r["tw"], y, lw=.8, color="k")
        for _, k in r["cyc_inv"][r["cyc_inv"].valide].iterrows():
            ax.axvspan(r["tw"][int(k.debut_insp)], r["tw"][int(k.haut)], color=COUL["insp"], alpha=.3, lw=0)
            ax.axvspan(r["tw"][int(k.fin_exp)], r["tw"][int(k.debut_insp_suiv)], color=COUL["pause"], alpha=.3, lw=0)
        ax.set_xlim(0, 30); ax.set_ylim(-1.5, 1.5); ax.set_yticks([])
        ligne = table.loc[nom]
        ax.set_ylabel(nom, rotation=0, ha="right", va="center", fontsize=8)
        ax.text(30.3, 0, ligne.lecture_automatique, fontsize=7, va="center")
        if i == 0:
            ax.set_title("30 premières secondes, signal INVERSÉ (bleu = inspiration, gris = pause)", fontsize=9)
        if i < n - 1:
            ax.set_xticks([])
        for j, (yy, c, coul) in enumerate([(-r["mes"], r["cyc_inv"], "C0"), (r["mes"], r["cyc_non_inv"], "C3")]):
            ax2 = fig.add_subplot(g[i, 1 + j])
            f = cycle_moyen(yy, c)
            ax2.plot(f, color=coul); ax2.set_xticks([]); ax2.set_yticks([])
            if i == 0:
                ax2.set_title("cycle moyen si inversion" if j == 0 else "cycle moyen sans inversion", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "synthese_polarite.png", dpi=80)
    plt.close(fig)


# ── Sensibilité aux seuils (préparée, à lancer après validation de la polarité) ──
def sensibilite(res: dict, polarite: int) -> pd.DataFrame:
    lignes = []
    for nom, r in res.items():
        y = polarite * r["mes"]
        hauts, bas = (r["hauts"], r["bas"]) if polarite > 0 else (r["bas"], r["hauts"])
        for s in PARAMS["seuils_sensibilite"]:
            c = cycles(y, hauts, bas, r["fs"], s)
            c = c[c.valide]
            lignes.append({"seance": nom, "seuil": s, "n_cycles": len(c),
                           **{f"{v}_med": c[v].median() for v in ["Ti", "Te", "Ttot", "Ti_Ttot", "Tpause"]}})
    return pd.DataFrame(lignes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--sessions", default="sessions_polarite.csv")
    ap.add_argument("--out", default="../data/polarite")
    ap.add_argument("--sensibilite", action="store_true")
    ap.add_argument("--polarite", type=int, default=-1, help="pour --sensibilite : -1 = inversé, 1 = d'origine")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seances = pd.read_csv(a.sessions)
    res, lignes = {}, []
    for _, row in seances.iterrows():
        nom = f"{row.participant}_jour{int(row.day)}"
        try:
            s = lire_seance(Path(a.data), row.participant, int(row.day))
            r = analyser(s)
            ind = indicateurs(r)
        except Exception as e:  # noqa: BLE001
            print(f"{nom}: ÉCHEC ({e})")
            lignes.append({"seance": nom, "erreur": str(e)})
            continue
        res[nom] = r
        lignes.append({"seance": nom, "duree_s": round(r["duree_s"], 1), "periode_s": round(r["t0_s"], 2),
                       "cycles_valides": int(r["cyc_inv"].valide.sum()) if not r["cyc_inv"].empty else 0,
                       "marge_debut_s": r["marge_debut_s"], "ecart_bord_fin": r["ecart_bord_fin"], **ind})
        figure_seance(nom, s, r, ind, out)
        print(f"{nom}: {ind['lecture_automatique']}")
    table = pd.DataFrame(lignes).set_index("seance")
    table.round(3).to_csv(out / "synthese_polarite.csv")
    pd.Series({k: str(v) for k, v in PARAMS.items()}).to_csv(out / "parametres.csv", header=["valeur"])
    if res:
        figure_synthese(res, table, out)
        bords = table["ecart_bord_fin"].max()
        print(f"\nContrôle des bords : erreur max en fin de fenêtre {100 * bords:.1f} % de l'amplitude "
              f"({'OK' if bords < PARAMS['test_bord_tolerance'] else 'À VÉRIFIER'}) ; "
              f"début de fenêtre à au moins {table['marge_debut_s'].min():.0f} s du début du fichier")
        print(table["lecture_automatique"].value_counts().to_string())
    if a.sensibilite:
        sens = sensibilite(res, a.polarite)
        sens.round(3).to_csv(out / "sensibilite_seuils.csv", index=False)
        # Résumé : pour chaque mesure, (1) variation de la médiane par rapport au seuil 10 %,
        # (2) le classement des séances reste-t-il le même d'un seuil à l'autre ? (Spearman vs 10 %)
        ref = sens[sens.seuil == 0.10].set_index("seance")
        resume = []
        for v in ["Ti", "Te", "Ttot", "Ti_Ttot", "Tpause"]:
            for s_ in PARAMS["seuils_sensibilite"]:
                cur = sens[sens.seuil == s_].set_index("seance")[f"{v}_med"]
                resume.append({"mesure": v, "seuil": s_,
                               "variation_mediane_vs_10pct": float((cur / ref[f"{v}_med"] - 1).median()),
                               "spearman_vs_10pct": float(cur.corr(ref[f"{v}_med"], method="spearman"))
                               if len(cur) > 2 else np.nan})
        pd.DataFrame(resume).round(3).to_csv(out / "sensibilite_resume.csv", index=False)
        print("sensibilite_seuils.csv et sensibilite_resume.csv écrits")


if __name__ == "__main__":
    main()
