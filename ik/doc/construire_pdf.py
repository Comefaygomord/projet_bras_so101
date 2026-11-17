#!/usr/bin/env python3
"""
construire_pdf.py : produit ik/cinematique_inverse_explications.pdf

    py construire_pdf.py              (≈ 2 min : calculs sur les 100 prises + une saisie simulée)

1. calcule toutes les VALEURS citées dans le texte (build/valeurs.tex : macros LaTeX) ;
2. trace les FIGURES (matplotlib -> build/fig_*.pdf) à partir des vraies données et du vrai code ;
3. extrait les fonctions citées DIRECTEMENT des fichiers source (ast) et les colore (pygments) -> build/code_*.tex ;
4. compile cinematique_inverse.tex avec XeLaTeX (2 passes) et copie le PDF dans ik/.
Bibliothèques : numpy, matplotlib, pygments, ast/csv/json/subprocess (stdlib) ; le code de ml_pince.
"""
import ast
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pygments import highlight
from pygments.formatters import LatexFormatter
from pygments.lexers import PythonLexer

DOC = os.path.dirname(os.path.abspath(__file__))
IK = os.path.dirname(DOC)
ML = os.path.join(os.path.dirname(IK), "ml_pince")
PROJET = os.path.dirname(ML)
BUILD = os.path.join(DOC, "build")
for p in (ML, IK, os.path.join(ML, "station")):
    sys.path.insert(0, p)

from modele_bras import JOINTS, fk_batch, pince_depuis_pas                 # noqa: E402
from cinematique_inverse import ik, limites_calibration, pince_de         # noqa: E402
from collisions import modele, pas_pince_ouverte, verifier_table          # noqa: E402
from trajectoire import planifier_saisie, min_jerk                         # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
V = {}           # valeurs -> macros LaTeX


def fr(x, chiffres=2):
    """Nombre au format français pour LaTeX : virgule décimale, puissance de 10 si très petit."""
    x = float(x)
    if x != 0 and abs(x) < 10 ** -chiffres:
        m, e = f"{x:.1e}".split("e")
        return "$" + m.replace(".", "{,}") + r"\times10^{" + str(int(e)) + "}$"
    return f"{x:.{chiffres}f}".replace(".", "{,}")


def fig(nom):
    plt.savefig(os.path.join(BUILD, f"fig_{nom}.pdf"))
    plt.close()


# ------------------------------------------------------------------ données
lignes = list(csv.DictReader(open(os.path.join(PROJET, "dataset_ml", "manifeste.csv"), encoding="utf-8")))
C = ("x_mm", "y_mm", "z_mm", "dx", "dy", "dz", "ux", "uy", "uz")
Y = np.array([[float(r[k]) for k in C] for r in lignes])
P = np.array([[int(r[f"pas_{i}"]) for i in range(1, 7)] for r in lignes], float)
o = json.load(open(os.path.join(PROJET, "dataset", "origine.json")))["pose"]
ORIGINE = [o[str(i)] for i in range(1, 7)]
LIM0 = limites_calibration(marge_pas=0)
LIM = limites_calibration()


def calculs():
    # --- roll : il ne change ni p ni d
    a = P[:10].copy()
    b = a.copy()
    b[:, 4] += 900
    ya, yb = pince_depuis_pas(a), pince_depuis_pas(b)
    e = np.abs(ya - yb)[:, :3].max()
    V["rollEcartP"] = "0" if e == 0 else fr(e)
    e = np.abs(ya - yb)[:, 3:6].max()
    V["rollEcartD"] = "0" if e < 1e-12 else fr(e)
    V["rollEcartU"] = fr(np.degrees(np.arccos(np.clip((ya[:, 6:9] * yb[:, 6:9]).sum(1), -1, 1))).mean(), 1)
    V["rollPasDeg"] = fr(900 * 360 / 4096, 1)
    # --- d dans le plan du bras : |d · n|, n = axe de l'épaule (perpendiculaire au plan du bras)
    m = modele()
    dn = []
    for pas in P:
        T = m.poses_liens(pas)
        j = m.joints["upper_arm_link"]
        n = (T[j["parent"]][:3, :3] @ __import__("collisions")._rpy(*j["rpy"]) @ np.array(j["axis"], float))
        d = pince_depuis_pas(pas[None])[0, 3:6]
        dn.append(abs(d @ n / np.linalg.norm(n)))
    V["dPlanMax"] = fr(np.degrees(np.arcsin(min(1.0, max(dn)))), 3)
    # --- IK sur les 100 prises (sans pose de départ) + cibles bruitées
    ep, ed, er, dp, dr, sol = [], [], [], [], [], []
    t0 = time.time()
    for c, pas in zip(Y, P):
        r = ik(c, LIM0, pince_pas=pas[5])                  # roll calculé depuis u
        ep.append(r["erreur_position_mm"]); ed.append(r["erreur_direction_deg"]); er.append(r["erreur_rotation_deg"])
        sol.append(r["pas"][:5])
        dp.append(np.abs(np.array(r["pas"][:4]) - pas[:4]).max())
        dr.append(abs(r["pas"][4] - pas[4]))
    V["ikTemps"] = fr((time.time() - t0) / len(Y))
    V["ikAtteint"] = str(len(Y))
    V["ikPosMax"] = fr(max(ep))
    V["ikDirMax"] = fr(max(ed))
    V["ikPasMax"] = fr(max(dp), 1)
    V["ikRotMax"] = fr(max(er))
    V["ikRollMax"] = fr(max(dr), 1)
    V["rollPlage"] = f"{LIM0[5][0]}--{LIM0[5][1]}"
    V["rollMort"] = fr(360 - (LIM0[5][1] - LIM0[5][0]) * 360 / 4096, 0)
    rng = np.random.default_rng(0)
    eb_p, eb_d, eb_r, ok = [], [], [], 0
    for c in Y[:40]:
        cb = c.copy()
        cb[:3] += rng.normal(0, 10, 3)
        cb[3:6] += rng.normal(0, 0.05, 3)
        cb[6:9] += rng.normal(0, 0.05, 3)
        r = ik(cb, LIM0)
        ok += r["atteignable"]; eb_p.append(r["erreur_position_mm"]); eb_d.append(r["erreur_direction_deg"])
        eb_r.append(r["erreur_rotation_deg"])
    V["bruitAtteint"], V["bruitN"] = str(ok), "40"
    V["bruitPosMed"], V["bruitDirMed"] = fr(np.median(eb_p)), fr(np.median(eb_d), 1)
    V["bruitRotMed"] = fr(np.median(eb_r), 1)
    # figure IK
    sol = np.array(sol)
    fig_ = plt.figure(figsize=(7, 2.6))
    ax = fig_.add_subplot(1, 2, 1)
    for k in range(5):
        ax.scatter(P[:, k], sol[:, k], s=8, label=JOINTS[k])
    ax.plot([700, 3400], [700, 3400], "k--", lw=0.7)
    ax.set_xlabel("pas réels (données)"); ax.set_ylabel("pas trouvés par l'IK"); ax.legend(fontsize=7)
    ax.set_title("(a) IK sur les 100 prises")
    ax = fig_.add_subplot(1, 2, 2)
    ax.hist(eb_d, bins=15, color="C3", alpha=0.8)
    ax.set_xlabel("écart de direction résiduel (°)"); ax.set_ylabel("nombre de cibles")
    ax.set_title("(b) cibles bruitées : position exacte,\ndirection au plus proche")
    fig("ik")
    # --- table : garde pince fermée / ouverte
    ouverte = pas_pince_ouverte(60, LIM0[6][0])
    g_f = [verifier_table(p)["garde_mm"] for p in P]
    g_o = [verifier_table(list(p[:5]) + [ouverte])["garde_mm"] for p in P]
    V["zTable"] = fr(m.z_table * 1000, 1)
    V["nSommets"] = f"{sum(len(s) for s in m.sommets.values()):,}".replace(",", "\\,")
    V["gardeMin"], V["gardeNeg"] = fr(min(g_f), 1), str(sum(g < 0 for g in g_f))
    V["pinceOuverte"], V["pinceFermee"] = str(ouverte), str(LIM0[6][0])
    plt.figure(figsize=(4.5, 2.4))
    plt.hist([g_f, g_o], bins=20, label=["pince telle qu'enregistrée", "pince ouverte 60°"], color=["C0", "C1"])
    plt.axvline(3, color="k", ls="--", lw=0.8)
    plt.text(3.5, plt.ylim()[1] * 0.85, "marge 3 mm", fontsize=7)
    plt.xlabel("garde au-dessus de la table (mm)"); plt.ylabel("prises"); plt.legend(fontsize=7)
    fig("table")
    # --- plans de saisie sur les 100 prises
    plans = [planifier_saisie(c, ORIGINE, ORIGINE, LIM) for c in Y]
    okp = [p for p in plans if p["atteignable"]]
    V["planOk"] = str(len(okp))
    V["planOkLibre"] = str(len(okp) + sum(planifier_saisie(c, ORIGINE, ORIGINE, LIM, roll_libre=True)["atteignable"]
                                          for c, p in zip(Y, plans) if not p["atteignable"]))
    V["planLigne"] = str(sum(p["segments"][2]["type"] == "ligne droite" for p in okp))
    V["planDuree"] = f"{np.median([p['duree_s'] for p in okp]):.0f}"
    V["planRefus"] = "; ".join(sorted({p["raison"].split("(")[0].strip() for p in plans if not p["atteignable"]}))
    return plans


def figure_bras(plan, pas_cible):
    """Vue de côté dans le plan du bras : sommets des pièces (gris), chaîne des repères, cible, d, approche, chemin."""
    m = modele()
    T = m.poses_liens(pas_cible)
    q_pan = np.radians((pas_cible[0] - 2048) * 360 / 4096 + 1.0)
    p_cible = np.array(plan["ik"]["pince_obtenue"][:3])
    az = np.arctan2(p_cible[1], p_cible[0])
    u = np.array([np.cos(az), np.sin(az), 0])                  # axe horizontal du plan du bras
    proj = lambda X: np.c_[X @ u, X[:, 2]]
    plt.figure(figsize=(6.2, 3.6))
    for l, S in m.sommets.items():
        X = (S @ T[l][:3, :3].T + T[l][:3, 3]) * 1000
        X = X[:: max(1, len(X) // 1500)]
        plt.scatter(*proj(X).T, s=0.3, color="0.75")
    chaine = ["base_link", "shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link"]
    O = np.array([T[l][:3, 3] * 1000 for l in chaine])
    plt.plot(*proj(O).T, "-o", color="C0", ms=4, lw=1.5, label="origines des repères (chaîne)")
    chemin = np.array([pince_de(p)[:3] for s in plan["segments"] if s["nom"] in ("approche", "descente") for p in s["poses"]])
    plt.plot(*proj(chemin).T, color="C2", lw=1.2, label="chemin du bout du servo 5 (approche + descente)")
    d = np.array(plan["ik"]["pince_obtenue"][3:6])
    pa = p_cible - plan["distance_approche_mm"] * d
    plt.scatter(*proj(p_cible[None]).T, color="C3", zorder=5, s=25, label="cible $p$")
    plt.scatter(*proj(pa[None]).T, color="C1", zorder=5, s=25, label="point d'approche $p_a = p - 60\\,d$")
    a0 = proj(p_cible[None])[0]
    dd = np.array([d @ u, d[2]])
    plt.annotate("", xy=a0 + 45 * dd, xytext=a0, arrowprops=dict(arrowstyle="->", color="C3", lw=1.5))
    plt.text(*(a0 + 50 * dd), "$d$", color="C3")
    plt.axhline(m.z_table * 1000, color="k", lw=1)
    plt.text(-60, m.z_table * 1000 - 12, "table", fontsize=7)
    plt.gca().set_aspect("equal")
    plt.xlabel("distance horizontale dans le plan du bras (mm)"); plt.ylabel("z (mm)")
    plt.legend(fontsize=6.5, loc="upper left")
    fig("bras")


def figure_min_jerk():
    t = np.linspace(0, 1, 400)
    s = 10 * t**3 - 15 * t**4 + 6 * t**5
    v = 30 * t**2 - 60 * t**3 + 30 * t**4
    a = 60 * t - 180 * t**2 + 120 * t**3
    fig_, axs = plt.subplots(1, 3, figsize=(7, 2))
    for ax, y, n in zip(axs, (s, v, a), ("$s(\\tau)$", "$s'(\\tau)$  (max 1,875)", "$s''(\\tau)$")):
        ax.plot(t, y, color="C0")
        ax.set_title(n)
        ax.set_xlabel("$\\tau = t/T$")
    fig("minjerk")


def simulation_saisie(cible):
    """Saisie complète en simulation, avec un espion qui enregistre pose, charge et consigne de la pince."""
    from station import Station, charger_config
    import simulation_modele
    cfg = charger_config(sim=True)
    cfg["calibration"] = os.path.join(tempfile.mkdtemp(), "calib.json")
    st = Station(cfg)
    st.demarrer(attendre_s=5)
    st.origine(timeout=40)
    simulation_modele.objet_dans_pince(1750)
    trace, fini, t0 = [], threading.Event(), time.perf_counter()

    def espion():
        while not fini.is_set():
            s = st.bus.snapshot()["telem"]
            if all(s[i] for i in st.ids):
                trace.append((time.perf_counter() - t0, [s[i]["pos"] for i in st.ids], s[6]["charge"]))
            time.sleep(0.02)
    threading.Thread(target=espion, daemon=True).start()
    r = st.saisir(cible, seuil_charge_pct=30, attente_s=1)
    fini.set()
    st.arreter()
    return r, trace


def figures_simulation(plan, r, trace):
    t = np.array([x[0] for x in trace])
    pos = np.array([x[1] for x in trace], float)
    ch = np.array([x[2] for x in trace])
    # écart à la droite pendant la descente
    p, d = np.array(plan["ik"]["pince_obtenue"][:3]), np.array(plan["ik"]["pince_obtenue"][3:6])
    L = plan["distance_approche_mm"]
    pa = p - L * d
    X = pince_depuis_pas(pos)[:, :3]
    s = (X - pa) @ d / L
    dist = np.linalg.norm(X - (pa + np.clip(s, 0, 1)[:, None] * L * d), axis=1)
    sel = (s > 0.02) & (s < 0.98) & (np.linalg.norm(X - p, axis=1) < L + 5)
    V["ligneMax"], V["lignePoints"] = fr(dist[sel].max()), str(int(sel.sum()))
    V["simDuree"] = f"{t[-1]:.0f}"
    pr = r["etapes"]["pincer"]
    V["simCharge"], V["simPos"], V["simConsigne"] = fr(pr["charge_pct"], 1), str(pr["position_pas"]), str(pr["consigne_pas"])
    V["simRaison"] = pr["raison"].replace("%", "\\%").replace("≥", "$\\geq$")
    fig_, axs = plt.subplots(1, 2, figsize=(7, 2.5))
    axs[0].plot(s[sel] * L, dist[sel], ".", ms=3)
    axs[0].set_xlabel("avancement le long de la droite (mm)"); axs[0].set_ylabel("écart à la droite (mm)")
    axs[0].set_title("(a) descente : écart à la droite")
    k = np.where(ch >= 25)[0]                       # instant du serrage (charge proche du seuil)
    i0 = k[0] if len(k) else len(t) // 2
    zone = slice(max(0, i0 - 120), min(len(t), i0 + 60))
    ax2 = axs[1].twinx()
    axs[1].plot(t[zone], pos[zone, 5], color="C0", label="position pince (pas)")
    axs[1].axhline(1750, color="C0", ls=":", lw=0.8)
    ax2.plot(t[zone], ch[zone], color="C3", label="charge (%)")
    ax2.axhline(30, color="C3", ls="--", lw=0.8)
    axs[1].set_xlabel("temps (s)"); axs[1].set_ylabel("position (pas)", color="C0"); ax2.set_ylabel("charge (%)", color="C3")
    axs[1].set_title("(b) serrage")
    ax2.grid(False)
    fig("simulation")
    # profils articulaires de toute la saisie
    plt.figure(figsize=(7, 2.4))
    for k2 in range(6):
        plt.plot(t, pos[:, k2], lw=1, label=JOINTS[k2])
    plt.xlabel("temps (s)"); plt.ylabel("position (pas)"); plt.legend(fontsize=6.5, ncol=3)
    fig("profils")


# ------------------------------------------------------------------ extraits de code (depuis les fichiers)
def source(fichier, *chemin):
    """Code source exact d'une fonction / méthode : source(fichier, "Classe", "methode") ou source(fichier, "fonction")."""
    txt = open(fichier, encoding="utf-8").read()
    noeud = ast.parse(txt)
    for nom in chemin:
        noeud = next(n for n in noeud.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == nom)
    lignes_ = txt.splitlines()[noeud.lineno - 1 - len(noeud.decorator_list): noeud.end_lineno]
    ind = min(len(l) - len(l.lstrip()) for l in lignes_ if l.strip())
    return "\n".join(l[ind:] for l in lignes_), noeud.lineno


def code(nom, fichier, *chemin, debut=None, fin=None):
    s, ligne = source(fichier, *chemin)
    L = s.splitlines()
    if debut is not None or fin is not None:
        L = L[debut:fin]
    s = "\n".join(L).replace("‖", "||")
    out = highlight(s, PythonLexer(), LatexFormatter(
        linenos=True, linenostart=ligne + (debut or 0),
        verboptions="frame=leftline,framerule=1.2pt,rulecolor=\\color{gris},fontsize=\\scriptsize,"
                    "numbersep=6pt,xleftmargin=4mm"))
    open(os.path.join(BUILD, f"code_{nom}.tex"), "w", encoding="utf-8").write(out)
    V["src" + nom.replace("_", "").capitalize()] = (os.path.relpath(fichier, PROJET).replace("\\", "/").replace("_", "\\_")
                                                    + f", ligne {ligne + (debut or 0)}")


def extraits():
    mb, ci = os.path.join(ML, "modele_bras.py"), os.path.join(IK, "cinematique_inverse.py")
    co, tr, st = os.path.join(IK, "collisions.py"), os.path.join(IK, "trajectoire.py"), os.path.join(ML, "station", "station.py")
    code("pasq", mb, "pas_vers_q")
    code("rodrigues", mb, "_rodrigues")
    code("fk", mb, "fk_batch")
    code("cible", mb, "pince_depuis_pas")
    code("ortho", mb, "orthonormer")
    code("ik", ci, "ik")
    code("roll", ci, "roll_pour_u")
    code("zmin", co, "ModeleCollision", "z_min")
    code("minjerk", tr, "min_jerk")
    code("articulaire", tr, "segment_articulaire")
    code("lineaire", tr, "segment_lineaire")
    code("consignes", st, "BusStation", "_cmd_consignes")
    code("suivre", st, "Station", "suivre")
    code("pincer", st, "Station", "pincer")
    open(os.path.join(BUILD, "pygments.tex"), "w", encoding="utf-8").write(LatexFormatter(style="friendly").get_style_defs())


def main():
    os.makedirs(BUILD, exist_ok=True)
    print("calculs sur les 100 prises…")
    plans = calculs()
    idx = 49
    figure_bras(plans[idx], plans[idx]["ik"]["pas"])
    figure_min_jerk()
    print("saisie simulée…")
    r, trace = simulation_saisie(list(Y[idx]))
    figures_simulation(plans[idx], r, trace)
    extraits()
    with open(os.path.join(BUILD, "valeurs.tex"), "w", encoding="utf-8") as f:
        for k, v in V.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("compilation XeLaTeX…")
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "cinematique_inverse.tex"],
                           cwd=DOC, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-3000:])
            raise SystemExit("échec de la compilation (voir cinematique_inverse.log)")
    shutil.copy(os.path.join(DOC, "cinematique_inverse.pdf"), os.path.join(IK, "cinematique_inverse_explications.pdf"))
    print("->", os.path.join(IK, "cinematique_inverse_explications.pdf"))


if __name__ == "__main__":
    main()
