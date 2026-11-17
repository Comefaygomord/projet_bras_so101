"""
webcam.py : capture d'images depuis la webcam du PC, pensé pour que Claude Code
puisse "voir" le bras (lire les images produites avec son outil Read).

Le nombre d'images dépend du mode (le contexte) :
  photo      -> 1 image   : on lit 5 images après le warm-up et on garde la plus nette.
  mouvement  -> 6 images  : réparties sur 3 s, pour observer un geste du bras.
  suivi      -> 12 images : réparties sur 6 s, pour un geste long (rejeu en boucle).
Pour mouvement/suivi, une planche contact (grille) est aussi écrite : une seule
image à lire pour voir toute la séquence.

Usage :
  python webcam.py                      # mode photo
  python webcam.py mouvement
  python webcam.py suivi --n 8 --duree 4
  python webcam.py --lister             # liste les caméras disponibles
  python webcam.py photo --camera 1

Bibliothèques : opencv-python (cv2), numpy.
"""
import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import cv2          # opencv-python
import numpy as np  # numpy

# mode -> (nombre d'images gardées, durée totale en s)
MODES = {
    "photo": (1, 0.0),
    "mouvement": (6, 3.0),
    "suivi": (12, 6.0),
}
WARMUP = 15          # images jetées au début : l'auto-exposition / balance des blancs se stabilise
CANDIDATS_PHOTO = 5  # en mode photo, on garde la plus nette parmi ces images
DOSSIER = Path(__file__).parent / "captures"


def ouvrir(index):
    """cv2.VideoCapture(index, backend) : ouvre la caméra n° index.
    CAP_DSHOW = DirectShow (Windows), s'ouvre bien plus vite que MSMF."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)  # backend par défaut en secours
    if not cap.isOpened():
        raise SystemExit(f"Caméra {index} introuvable (essaie --lister).")
    # On demande du 1280x720 ; le pilote prend la résolution la plus proche qu'il supporte.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def lire(cap):
    """cap.read() -> (ok, image) ; image = tableau numpy (hauteur, largeur, 3) en BGR, uint8."""
    ok, img = cap.read()
    if not ok:
        raise SystemExit("Lecture de la caméra impossible (occupée par une autre appli ?).")
    return img


def nettete(img):
    """Variance du laplacien (cv2.Laplacian) sur l'image en niveaux de gris.
    Laplacien : \\nabla^2 I = d2I/dx2 + d2I/dy2, il répond fort sur les bords.
    Image floue -> peu de bords nets -> variance faible. Plus c'est grand, plus c'est net."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gris, cv2.CV_64F).var()


def planche(images, largeur_vignette=480):
    """Assemble les images en grille (numpy : np.hstack / np.vstack).
    Colonnes = ceil(sqrt(n)) pour avoir une grille à peu près carrée."""
    h, w = images[0].shape[:2]
    hv = int(h * largeur_vignette / w)
    vign = []
    for i, img in enumerate(images):
        v = cv2.resize(img, (largeur_vignette, hv))
        cv2.putText(v, f"{i}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        vign.append(v)
    cols = math.ceil(math.sqrt(len(vign)))
    while len(vign) % cols:
        vign.append(np.zeros_like(vign[0]))  # cases vides en noir
    lignes = [np.hstack(vign[i:i + cols]) for i in range(0, len(vign), cols)]
    return np.vstack(lignes)


def capturer(mode, n, duree, index):
    cap = ouvrir(index)
    try:
        for _ in range(WARMUP):
            lire(cap)

        if mode == "photo":
            candidats = [lire(cap) for _ in range(CANDIDATS_PHOTO)]
            images = [max(candidats, key=nettete)]
            instants = [0.0]
        else:
            # n images espacées de dt = duree / (n - 1) ; on vide le buffer entre deux prises
            dt = duree / max(n - 1, 1)
            images, instants = [], []
            t0 = time.perf_counter()
            for k in range(n):
                cible = t0 + k * dt
                while time.perf_counter() < cible:
                    cap.grab()  # grab() : prend l'image sans la décoder, garde le flux "frais"
                images.append(lire(cap))
                instants.append(time.perf_counter() - t0)
    finally:
        cap.release()

    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
    dossier = DOSSIER / f"{horodatage}_{mode}"
    dossier.mkdir(parents=True, exist_ok=True)
    chemins = []
    for k, (img, t) in enumerate(zip(images, instants)):
        p = dossier / f"img_{k:02d}_t{t:.2f}s.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        chemins.append(p)
    if len(images) > 1:
        p = dossier / "planche.jpg"
        cv2.imwrite(str(p), planche(images), [cv2.IMWRITE_JPEG_QUALITY, 85])
        chemins.append(p)

    h, w = images[0].shape[:2]
    print(f"{len(images)} image(s) {w}x{h} -> {dossier.resolve()}")
    for p in chemins:
        print(p.resolve())


def lister(max_index=5):
    try:  # coupe les WARN d'OpenCV pour les index sans caméra
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, img = cap.read()
            print(f"camera {i} : {'OK ' + str(img.shape[1]) + 'x' + str(img.shape[0]) if ok else 'ouverte mais pas d image'}")
        cap.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Capture webcam pour Claude Code.")
    ap.add_argument("mode", nargs="?", default="photo", choices=MODES)
    ap.add_argument("--n", type=int, help="nombre d'images (remplace la valeur du mode)")
    ap.add_argument("--duree", type=float, help="durée totale en s (remplace la valeur du mode)")
    ap.add_argument("--camera", type=int, default=0, help="index de la caméra (0 = intégrée)")
    ap.add_argument("--lister", action="store_true", help="liste les caméras et quitte")
    a = ap.parse_args()

    if a.lister:
        lister()
    else:
        n_def, d_def = MODES[a.mode]
        capturer(a.mode, a.n or n_def, a.duree if a.duree is not None else d_def, a.camera)
