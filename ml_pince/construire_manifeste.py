#!/usr/bin/env python3
"""
construire_manifeste.py : (re)calcule les cibles de dataset_ml et écrit le manifeste à plat.

Pour chaque prise_xxxx/ :
  - cible = modele_bras.pince_depuis_pas(pose_finale.pas) = [x, y, z (mm), dx, dy, dz, ux, uy, uz]
  - écrite dans prise.json, clé "pince" (le reste du fichier n'est pas touché, écriture atomique)
manifeste.csv : 1 ligne = 1 prise = 1 exemple (image dessus, image côté, cible, split).
Split train/val = celui tiré une fois à la création du dataset (augmentation.json, "prises_val", par prise).
manifeste_meta.json : milieux et programme utilisés -> on sait si les cibles sont à jour.

À relancer si un milieu change dans modele_bras.py. Toujours le même résultat (déterministe).
Depuis ton code :  from construire_manifeste import construire ; construire()
En ligne de commande :  py construire_manifeste.py
Bibliothèques : numpy (via modele_bras), json/csv/os (stdlib).
"""
import csv
import json
import os
from datetime import datetime

from modele_bras import CIBLE, DATASET, MILIEU_DEG, pince_depuis_pas


def ecrire_json(chemin, data):
    tmp = chemin + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, chemin)


def construire(verbeux=True):
    """Recalcule les cibles des 100 prises et réécrit manifeste.csv, manifeste_meta.json et la clé \"pince\" des prise.json.
    Renvoie {n_prises, n_train, n_val, manifeste}."""
    with open(os.path.join(DATASET, "augmentation.json"), encoding="utf-8") as f:
        val = set(json.load(f)["prises_val"])
    prises = sorted(d for d in os.listdir(DATASET) if d.startswith("prise_") and os.path.isdir(os.path.join(DATASET, d)))
    for p in prises:
        for n in ("dessus.png", "cote.png"):
            if not os.path.exists(os.path.join(DATASET, p, n)):
                raise FileNotFoundError(f"{p}/{n} manquant : arrêt, rien n'est écrit.")
    infos = []
    for p in prises:
        with open(os.path.join(DATASET, p, "prise.json"), encoding="utf-8") as f:
            infos.append(json.load(f))
    pas = [[d["pose_finale"][str(i)]["pas"] for i in range(1, 7)] for d in infos]
    Y = pince_depuis_pas(pas)

    for p, d, y in zip(prises, infos, Y):
        d["pince"] = {**{k: round(float(v), 5) for k, v in zip(CIBLE, y)},
                      "definition": "p = bout du servo 5 (gripper_link, mm) ; d = direction des doigts ; u = direction mâchoire fixe -> mâchoire mobile (porte le roll) ; repère base",
                      "programme": "ml_pince/modele_bras.py"}
        ecrire_json(os.path.join(DATASET, p, "prise.json"), d)

    with open(os.path.join(DATASET, "manifeste.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "dessus", "cote"] + CIBLE
                   + ["session_origine", "prise_origine", "version_calibration"] + [f"pas_{i}" for i in range(1, 7)])
        for p, d, y, ps in zip(prises, infos, Y, pas):
            w.writerow([p, "val" if p in val else "train", f"{p}/dessus.png", f"{p}/cote.png"]
                       + [f"{v:.2f}" for v in y[:3]] + [f"{v:.5f}" for v in y[3:]]
                       + [d.get("session_origine", ""), d.get("prise_origine", ""), d.get("version_calibration", "")]
                       + ps)

    n_val = sum(p in val for p in prises)
    ecrire_json(os.path.join(DATASET, "manifeste_meta.json"), {
        "date": datetime.now().isoformat(timespec="seconds"),
        "n_prises": len(prises), "n_train": len(prises) - n_val, "n_val": n_val,
        "images": "images d'origine (éclairage réel, filigranes corrigés) ; variantes d'éclairage supprimées",
        "cible": CIBLE, "programme": "ml_pince/modele_bras.py",
        "conversion": "q = (pas - 2048) * 2pi/4096 + milieu ; signes +1", "milieux_deg": MILIEU_DEG,
        "split": "augmentation.json / prises_val (graine 0, par prise)",
    })
    sortie = {"n_prises": len(prises), "n_train": len(prises) - n_val, "n_val": n_val,
              "manifeste": os.path.join(DATASET, "manifeste.csv")}
    if verbeux:
        print(f"{len(prises)} prises | train {len(prises) - n_val} / val {n_val} -> {sortie['manifeste']}")
    return sortie


def main():
    construire()


if __name__ == "__main__":
    main()
