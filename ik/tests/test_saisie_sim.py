"""Test sans matériel de la saisie complète (station simulée, servos calés sur le modèle 3D, objet simulé).
    py tests/test_saisie_sim.py
Vérifie : plan d'une cible du dataset, exécution (ouvrir, approche, descente en ligne droite, pincer, remontée,
retour à l'origine, attente, relâchement), suivi réel de la ligne droite, serrage sur objet, refus d'une cible
impossible, serrage sans objet.
"""
import csv
import os
import sys
import tempfile
import threading
import time

import numpy as np

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML = os.path.join(os.path.dirname(ICI), "ml_pince")
sys.path.insert(0, os.path.join(ML, "station"))
from station import Station, charger_config          # noqa: E402
import simulation_modele                              # noqa: E402
from cinematique_inverse import pince_de              # noqa: E402

erreurs = []


def verifier(nom, cond, detail=""):
    print(f"  {'OK ' if cond else 'ÉCHEC'} {nom} {detail}")
    if not cond:
        erreurs.append(nom)


cfg = charger_config(sim=True)
cfg["calibration"] = os.path.join(tempfile.mkdtemp(), "calib.json")
cfg["camera_dessus"] = cfg["camera_cote"] = "SIM"
st = Station(cfg)
st.demarrer(attendre_s=5)
lignes = list(csv.DictReader(open(os.path.join(os.path.dirname(ML), "dataset_ml", "manifeste.csv"), encoding="utf-8")))
cible = [float(lignes[49][k]) for k in ("x_mm", "y_mm", "z_mm", "dx", "dy", "dz", "ux", "uy", "uz")]
print("cible (prise_0050) :", np.round(cible, 2).tolist())

# 1. départ à l'origine
o = st.origine(timeout=40)
verifier("origine", o["arrive"], str(o["pose"]))

# 2. plan seul
plan = st.planifier_saisie(cible)
verifier("plan atteignable", plan["atteignable"], f"{plan['raison']} ; descente : {plan['segments'][2]['type']} ; "
         f"{plan['duree_s']:.1f} s")

# 3. pendant l'exécution, on enregistre la position réelle de la pince pour mesurer l'écart à la ligne droite
traces, fini = [], threading.Event()


def espion():
    while not fini.is_set():
        p = st.pose()
        if None not in p:
            traces.append(pince_de(p))
        time.sleep(0.05)


simulation_modele.objet_dans_pince(1750)
threading.Thread(target=espion, daemon=True).start()
t0 = time.time()
r = st.saisir(cible, seuil_charge_pct=30, attente_s=3)
fini.set()
verifier("saisie exécutée", r["execute"] and r["raison"] == "ok", f"{r.get('raison')} en {time.time() - t0:.1f} s")
e = r["etapes"]
p_desc = pince_de(e["descente"]["pose"])
verifier("arrivée sur la cible", np.linalg.norm(p_desc[:3] - cible[:3]) < 3,
         f"écart {np.linalg.norm(p_desc[:3] - cible[:3]):.2f} mm")
verifier("pince : objet détecté", e["pincer"]["objet"], f"{e['pincer']['raison']} ; position {e['pincer']['position_pas']}, "
         f"consigne {e['pincer']['consigne_pas']}, charge {e['pincer']['charge_pct']} %")
origine = [st.pose_origine()[i] for i in st.ids]
lim = st.limites()
borne = [min(max(origine[k], lim[k + 1][0]), lim[k + 1][1]) for k in range(5)]
verifier("retour à l'origine", max(abs(a - b) for a, b in zip(e["retour"]["pose"][:5], borne)) <= 25,
         f"{e['retour']['pose']}")
verifier("tout relâché à la fin", not any(st.etat()["servos"]["couple"]))

# écart réel à la ligne droite pendant la descente : distance des points tracés au segment [p_a, p]
p, d = np.array(plan["ik"]["pince_obtenue"][:3]), np.array(plan["ik"]["pince_obtenue"][3:6])
p_a = p - plan["distance_approche_mm"] * d
T = np.array([t[:3] for t in traces])
s = np.clip((T - p_a) @ d / plan["distance_approche_mm"], 0, 1)
dist = np.linalg.norm(T - (p_a + s[:, None] * plan["distance_approche_mm"] * d), axis=1)
proches = dist[(s > 0.05) & (s < 0.95) & (np.linalg.norm(T - p, axis=1) < plan["distance_approche_mm"] + 5)]
verifier("descente rectiligne (mesurée)", len(proches) > 5 and proches.max() < 3,
         f"{len(proches)} points sur le segment, écart max à la droite {proches.max() if len(proches) else -1:.2f} mm")

# 4. cible impossible : le bras ne doit pas bouger
st.origine(timeout=40)
avant = st.pose()
r = st.saisir([600, 0, 100, 0, 0, -1])
verifier("cible impossible refusée sans bouger", not r["execute"] and max(abs(a - b) for a, b in zip(avant, st.pose())) < 5,
         r["plan"]["raison"][:80])

# 5. pincer sans objet : se ferme jusqu'à la butée
simulation_modele.objet_dans_pince(None)
st.ouvrir_pince(60)
r = st.pincer(30)
verifier("pincer sans objet", not r["objet"] and abs(r["position_pas"] - st.limites(0)[6][0]) < 15, r["raison"])

st.arreter()
print("RÉSULTAT :", "tout OK" if not erreurs else f"ÉCHECS {erreurs}")
sys.exit(1 if erreurs else 0)
