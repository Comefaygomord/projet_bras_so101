"""
suivi.py : pipeline SUIVI = le lien entre ton entraînement, l'affichage et les fichiers de résultats.

    from suivi import Suivi
    suivi = Suivi("mon_essai", normaliseur=norm)     # crée runs/mon_essai/, ouvre la visu si besoin et l'efface
    for epoch in range(...):
        ... entraînement ...
        suivi.fin_epoch(epoch, ids_val, Y_val_mm, pred_val_mm, perte=loss)
    suivi.fin()

À chaque fin_epoch :
  1. calcule les erreurs (evaluation.py) : position en mm, direction et rotation des mâchoires en degrés ;
  2. affiche une ligne dans le terminal ;
  3. ajoute une ligne à runs/<nom>/historique.csv (epoch, perte, erreurs) ;
  4. envoie les prédictions à la visu (visu/serveur.py doit tourner ; sinon un avertissement, et ça continue) ;
  5. garde runs/<nom>/meilleures_predictions.csv quand l'erreur de position moyenne s'améliore.
Bibliothèques : numpy, csv/json/os/time (stdlib) ; visu/client_visu.py (urllib).
"""
import csv
import json
import os
import sys
import time

import numpy as np

from evaluation import erreurs, resume, texte
from modele_bras import CIBLE, MILIEU_DEG

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ICI, "visu"))
from client_visu import VisuPince   # noqa: E402

RUNS = os.path.join(ICI, "runs")


class Suivi:
    def __init__(self, nom, normaliseur=None, visu=True, url="http://127.0.0.1:8765", config=None, ouvrir_visu=True):
        """nom : dossier runs/<nom>/ ; normaliseur : sauvegardé avec le run ; visu=False : pas d'envoi ;
        ouvrir_visu=True : si aucun visualiseur ne tourne, en ouvre un dans ce programme (+ onglet du navigateur)."""
        self.dossier = os.path.join(RUNS, nom)
        os.makedirs(self.dossier, exist_ok=True)
        if visu and ouvrir_visu:
            import urllib.request
            try:
                urllib.request.urlopen(url + "/api/etat", timeout=0.5)
            except OSError:
                from serveur import demarrer
                self.serveur_visu = demarrer(port=int(url.rsplit(":", 1)[1]), navigateur=True)
        self.visu = VisuPince(url) if visu else None
        if self.visu:
            self.visu.effacer()
        if normaliseur is not None:
            normaliseur.sauver(os.path.join(self.dossier, "normalisation.json"))
        with open(os.path.join(self.dossier, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"nom": nom, "debut": time.strftime("%Y-%m-%d %H:%M:%S"), "cible": CIBLE,
                       "milieux_deg": MILIEU_DEG, **(config or {})}, f, indent=2, ensure_ascii=False)
        self.histo = os.path.join(self.dossier, "historique.csv")
        with open(self.histo, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "perte", "position_mm_moy", "position_mm_med", "direction_deg_moy",
                                    "direction_deg_med", "rotation_deg_moy", "rotation_deg_med", "t_s"])
        self.t0, self.meilleur = time.time(), np.inf

    def fin_epoch(self, epoch, ids, Y_vrai_mm, Y_pred_mm, perte=None, envoyer=True):
        """Y_vrai_mm, Y_pred_mm : (N, 9) en mm + d + u (utiliser normaliseur.decoder avant)."""
        Y_pred_mm = np.asarray(Y_pred_mm, float)
        e = erreurs(Y_vrai_mm, Y_pred_mm)
        r = resume(e)
        with open(self.histo, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, "" if perte is None else f"{perte:.6f}",
                                    f"{r['position_mm']['moyenne']:.2f}", f"{r['position_mm']['mediane']:.2f}",
                                    f"{r['direction_deg']['moyenne']:.2f}", f"{r['direction_deg']['mediane']:.2f}",
                                    *([f"{r['rotation_deg']['moyenne']:.2f}", f"{r['rotation_deg']['mediane']:.2f}"]
                                      if "rotation_deg" in r else ["", ""]),
                                    f"{time.time() - self.t0:.1f}"])
        ligne = f"epoch {epoch:4d}" + ("" if perte is None else f"  perte {perte:.4f}") + f"  | val : {texte(e)}"
        if r["position_mm"]["moyenne"] < self.meilleur:
            self.meilleur = r["position_mm"]["moyenne"]
            self._sauver_predictions(ids, Y_vrai_mm, Y_pred_mm, e)
            ligne += "  *"
        print(ligne)
        if self.visu and envoyer:
            self.visu.envoyer_lot(ids, Y_pred_mm, info=f"epoch {epoch} · {r['position_mm']['moyenne']:.1f} mm · "
                                                       f"{r['direction_deg']['moyenne']:.1f}°"
                                                       + (f" · rot {r['rotation_deg']['moyenne']:.1f}°" if "rotation_deg" in r else ""))
        return r

    def _sauver_predictions(self, ids, Y_vrai, Y_pred, e):
        with open(os.path.join(self.dossier, "meilleures_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id"] + [f"vrai_{k}" for k in CIBLE] + [f"pred_{k}" for k in CIBLE]
                       + ["erreur_position_mm", "erreur_direction_deg", "erreur_rotation_deg"])
            for i, pid in enumerate(ids):
                w.writerow([pid] + [f"{v:.4f}" for v in Y_vrai[i]] + [f"{v:.4f}" for v in Y_pred[i]]
                           + [f"{e['position_mm'][i]:.2f}", f"{e['direction_deg'][i]:.2f}",
                              f"{e['rotation_deg'][i]:.2f}" if "rotation_deg" in e else ""])

    def fin(self):
        print(f"meilleure erreur de position moyenne (val) : {self.meilleur:.1f} mm -> {self.dossier}")
