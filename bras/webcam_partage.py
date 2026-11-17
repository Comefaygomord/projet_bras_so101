#!/usr/bin/env python3
"""
Vue EN DIRECT de la webcam + partage avec Claude Code.
La fenêtre s'affiche pour toi, et toutes les 0,5 s la dernière image est écrite dans
captures/direct_dernier.jpg (écriture dans un fichier temporaire puis os.replace, atomique :
Claude ne lit jamais une image à moitié écrite). Une seule appli peut ouvrir la webcam à la fois,
c'est pour ça que Claude lit ce fichier au lieu d'ouvrir la caméra lui-même.

    py webcam_partage.py              (caméra 0)
    py webcam_partage.py --camera 1

Touches dans la fenêtre : espace = photo dans captures/, m = miroir on/off, q ou Échap = quitter.

Boucle : cap.read() (opencv) -> cv2.imshow (affiche le tableau numpy BGR) -> cv2.waitKey(1)
(attend 1 ms un appui clavier ET laisse la fenêtre se redessiner ; sans lui, rien ne s'affiche).
FPS = moyenne glissante exponentielle : fps <- 0,9·fps + 0,1·(1/dt), lisse le bruit image par image.

Bibliothèques : opencv-python (cv2) ; ouvrir/lire/DOSSIER viennent de webcam.py.
"""
import argparse
import os
import time
from datetime import datetime

import cv2                                     # opencv-python

from webcam import DOSSIER, lire, ouvrir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()

    cap = ouvrir(a.camera)
    fen = "Webcam (espace = photo, m = miroir, q = quitter)"
    miroir, fps, t = False, 0.0, time.perf_counter()
    DOSSIER.mkdir(parents=True, exist_ok=True)
    partage, tmp, t_part = DOSSIER / "direct_dernier.jpg", DOSSIER / "direct_tmp.jpg", 0.0
    try:
        while True:
            img = lire(cap)
            if miroir:
                img = cv2.flip(img, 1)                         # 1 = symétrie gauche-droite
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t, 1e-6)
            t = now
            if now - t_part > 0.5:
                cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                os.replace(tmp, partage)                       # remplacement atomique
                t_part = now
            aff = img.copy()
            cv2.putText(aff, f"{fps:4.1f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(fen, aff)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(fen, cv2.WND_PROP_VISIBLE) < 1:
                break                                          # q, Échap, ou fenêtre fermée à la croix
            if k == ord("m"):
                miroir = not miroir
            if k == ord(" "):
                DOSSIER.mkdir(parents=True, exist_ok=True)
                p = DOSSIER / f"direct_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(p), img)
                print(f"Photo : {p.resolve()}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
