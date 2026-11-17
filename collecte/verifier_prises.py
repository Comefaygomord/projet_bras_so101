#!/usr/bin/env python3
"""
verifier_prises.py : revoir les prises enregistrées (les 2 photos côte à côte + la pose finale).

    py verifier_prises.py                 dataset/ du projet
    py verifier_prises.py chemin/dataset

Touches : → ou d = suivante, ← ou a = précédente, q / Échap = quitter.
Bibliothèques : opencv-python (cv2), numpy.
"""
import json
import os
import sys

import cv2  # opencv-python
import numpy as np  # numpy

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from dataset import Dataset  # noqa: E402

racine = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ICI, "..", "dataset")
ds = Dataset(racine, [1, 2, 3, 4, 5, 6])
prises = ds.prises()
if not prises:
    sys.exit(f"Aucune prise dans {os.path.abspath(racine)}")

k = len(prises) - 1
while True:
    p = prises[k]
    info = json.load(open(os.path.join(p, "prise.json"), encoding="utf-8"))
    imgs = [cv2.imread(os.path.join(p, f"{n}.png")) for n in ("dessus", "cote")]
    img = np.hstack(imgs)                     # côte à côte (même résolution)
    bande = np.full((40 + 22 * 7, img.shape[1], 3), 30, np.uint8)
    lignes = [f"{os.path.relpath(p, racine)}   ({k + 1}/{len(prises)})   calibration v{info['version_calibration']}"
              f"   ecart cameras {info['ecart_cameras_ms']} ms   ecart origine max {info['ecart_origine_max_pas']} pas"]
    for i, v in info["pose_finale"].items():
        lignes.append(f"servo {i}: {v['pas']:5d} pas  {v['deg']:+8.2f} deg  (bougeait de {v['etendue_pas']} pas)")
    for j, l in enumerate(lignes):
        cv2.putText(bande, l, (10, 28 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imshow("prises (fleches, q)", np.vstack([img, bande]))
    t = cv2.waitKeyEx(0)
    if t in (ord("q"), 27, -1):
        break
    if t in (ord("d"), 2555904):     # 2555904 = flèche droite sous Windows (waitKeyEx)
        k = min(k + 1, len(prises) - 1)
    if t in (ord("a"), 2424832):     # flèche gauche
        k = max(k - 1, 0)
cv2.destroyAllWindows()
