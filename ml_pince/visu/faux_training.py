#!/usr/bin/env python3
"""
faux_training.py : FAUX training pour tester le visualiseur (pas de vrai modèle).

    from faux_training import faux_training
    faux_training(epochs=10, pause_s=2)          # le visualiseur doit tourner (serveur.demarrer())

Lit dataset_ml/manifeste.csv (split "val"). Fausse prédiction = cible + bruit qui diminue à chaque époque :
    p̂ = p + N(0, σ_e) (mm)      d̂ = d + N(0, σ_e/200)   û = u + N(0, σ_e/100)   (le serveur orthonormalise)   σ_e = 60 · 0.6^e
Lignes à recopier dans ton vrai training : # <-- VISU
Bibliothèques : numpy, csv/os/sys/time (stdlib).
"""
import csv
import os
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
sys.path.insert(0, os.path.dirname(ICI))
from client_visu import VisuPince                                        # noqa: E402  <-- VISU
from modele_bras import CIBLE, DATASET                                   # noqa: E402


def faux_training(epochs=10, pause_s=2.0, url="http://127.0.0.1:8765"):
    """Envoie `epochs` séries de fausses prédictions au visualiseur. Renvoie l'erreur moyenne de chaque époque (mm)."""
    with open(os.path.join(DATASET, "manifeste.csv"), encoding="utf-8") as f:
        lignes = [r for r in csv.DictReader(f) if r["split"] == "val"]
    ids = [r["id"] for r in lignes]
    Y = np.array([[float(r[k]) for k in CIBLE] for r in lignes])
    visu = VisuPince(url)                                                  # <-- VISU
    visu.effacer()                                                         # <-- VISU (nouveau run)
    rng, erreurs = np.random.default_rng(0), []
    for epoch in range(epochs):
        s = 60 * 0.6 ** epoch
        pred = Y.copy()                                                    # ici : pred = model(images)
        pred[:, :3] += rng.normal(0, s, (len(Y), 3))
        pred[:, 3:6] += rng.normal(0, s / 200, (len(Y), 3))
        pred[:, 6:9] += rng.normal(0, s / 100, (len(Y), 3))
        err = float(np.linalg.norm(pred[:, :3] - Y[:, :3], axis=1).mean())
        erreurs.append(err)
        print(f"epoch {epoch}  erreur position moyenne (val) {err:6.1f} mm")
        visu.envoyer_lot(ids, pred, info=f"epoch {epoch} · {err:.1f} mm")  # <-- VISU
        time.sleep(pause_s)
    return erreurs


if __name__ == "__main__":
    faux_training(url=os.environ.get("VISU_URL", "http://127.0.0.1:8765"))
