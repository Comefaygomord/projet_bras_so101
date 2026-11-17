"""
cameras.py : un thread par caméra, qui garde SEULEMENT la dernière image + son horodatage.

Pourquoi un thread qui lit en boucle ? cv2.VideoCapture garde un petit tampon interne : si on ne lit
pas en continu, la prochaine image lue peut dater de plusieurs centaines de ms. En lisant sans arrêt,
on a toujours l'image la plus récente.

Source d'une caméra (config.json) :
  - un entier  : index de webcam Windows (0 = webcam du PC, ou la webcam virtuelle du client DroidCam)
  - une URL    : flux réseau DroidCam, ex. "http://192.168.1.42:4747/video"
  - "SIM"      : fausse caméra (simulation.FakeCamera)

Bibliothèques : opencv-python (cv2), numpy, threading (stdlib).
"""
import threading
import time

import cv2  # opencv-python
import numpy as np  # numpy


def ouvrir(source, largeur, hauteur, nom="cam"):
    """Renvoie un objet type cv2.VideoCapture ouvert, ou None."""
    if isinstance(source, str) and source.upper() == "SIM":
        from simulation import FakeCamera
        return FakeCamera(nom, largeur, hauteur)
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if isinstance(source, str) and source.lower().split(":")[0] in ("msmf", "dshow"):
        # "msmf:1" / "dshow:1" : choisir le backend Windows (certaines webcams virtuelles,
        # comme celle du client DroidCam, ne marchent qu'avec l'un des deux)
        nom_b, idx = source.lower().split(":")
        cap = cv2.VideoCapture(int(idx), cv2.CAP_MSMF if nom_b == "msmf" else cv2.CAP_DSHOW)
    elif isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)   # DirectShow : ouverture rapide sous Windows
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)  # flux HTTP MJPEG (DroidCam)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)    # ignoré par certains backends, sans danger
    return cap


class CameraThread(threading.Thread):
    def __init__(self, nom, source, largeur=640, hauteur=480):
        super().__init__(daemon=True, name=f"cam-{nom}")
        self.nom, self.source, self.largeur, self.hauteur = nom, source, largeur, hauteur
        self.cond = threading.Condition()   # réveille ceux qui attendent une nouvelle image
        self.frame, self.t, self.seq = None, 0.0, 0
        self.fps, self.erreur = 0.0, "connexion…"
        self._prec = None   # échantillon de l'image précédente (détection des doublons)
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            cap = ouvrir(self.source, self.largeur, self.hauteur, self.nom)
            if cap is None:
                self.erreur = f"impossible d'ouvrir {self.source!r}"
                self.stop_flag.wait(2)
                continue
            self.erreur = ""
            t_prec, echecs = time.perf_counter(), 0
            while not self.stop_flag.is_set():
                ok, img = cap.read()
                now = time.perf_counter()     # horloge unique du processus, prise À LA RÉCEPTION
                if not ok or img is None:
                    echecs += 1
                    if echecs > 30:
                        self.erreur = "flux perdu, reconnexion…"
                        break
                    time.sleep(0.01)
                    continue
                echecs = 0
                # La webcam virtuelle DroidCam renvoie plusieurs fois la MÊME image (~190 « fps »).
                # On compare un échantillon de pixels (1 sur 16 dans chaque direction) à l'image
                # précédente : identique -> doublon ignoré (fps réels, photo = vraie nouvelle image).
                ech = img[::16, ::16]
                if self._prec is not None and ech.shape == self._prec.shape and np.array_equal(ech, self._prec):
                    continue
                self._prec = ech.copy()
                if img.shape[1] != self.largeur or img.shape[0] != self.hauteur:
                    img = cv2.resize(img, (self.largeur, self.hauteur), interpolation=cv2.INTER_AREA)
                dt = now - t_prec
                t_prec = now
                with self.cond:
                    self.frame, self.t, self.seq = img, now, self.seq + 1
                    inst = 1 / max(dt, 1e-6)
                    self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else min(inst, 60)
                    self.cond.notify_all()
            cap.release()

    def derniere(self):
        with self.cond:
            return self.frame, self.t, self.seq

    def vivante(self, age_max=1.0):
        return self.frame is not None and time.perf_counter() - self.t < age_max and not self.erreur

    def attendre_apres(self, t0, timeout):
        """Attend la première image REÇUE après l'instant t0. Renvoie (img, t) ou (None, None)."""
        fin = time.perf_counter() + timeout
        with self.cond:
            while self.t <= t0:
                reste = fin - time.perf_counter()
                if reste <= 0:
                    return None, None
                self.cond.wait(reste)
            return self.frame.copy(), self.t

    def arreter(self):
        self.stop_flag.set()


def photo_simultanee(cams, timeout=2.0):
    """Prend une image de CHAQUE caméra, toutes reçues après le même instant t0.

    On attend les deux caméras EN PARALLÈLE (un thread par caméra), donc l'écart entre les deux
    images = écart entre leurs arrivées (~1 période d'image, ≤ 33 ms à 30 fps), plus la latence réseau
    du téléphone (non mesurée ici ; sans importance car le bras est immobile à l'origine).
    Si UNE caméra ne répond pas : exception, rien n'est gardé (jamais de photo à moitié).
    """
    t0 = time.perf_counter()
    res = {}

    def prendre(c):
        res[c.nom] = c.attendre_apres(t0, timeout)

    th = [threading.Thread(target=prendre, args=(c,)) for c in cams]
    for t in th:
        t.start()
    for t in th:
        t.join()
    manquantes = [n for n, (img, _) in res.items() if img is None]
    if manquantes:
        raise RuntimeError(f"pas d'image de : {', '.join(manquantes)}")
    return t0, {n: img for n, (img, _) in res.items()}, {n: t for n, (_, t) in res.items()}


def ecart_images(a, b):
    """Différence moyenne (0..255) entre deux images en niveaux de gris, réduites en 160x120 et floutées
    (pour ignorer le bruit du capteur). Sert à détecter qu'une caméra a bougé entre deux sessions."""
    def prep(x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(cv2.resize(g, (160, 120)), (5, 5), 0).astype(np.float32)
    return float(np.mean(np.abs(prep(a) - prep(b))))


def lister_cameras(n=6, dossier=None):
    """Teste les index 0..n-1 avec les 2 backends Windows. Renvoie [(source, largeur, hauteur)].
    Si `dossier` est donné, y enregistre une image de chaque caméra (pour savoir laquelle est laquelle)."""
    import os
    trouvees = []
    for nom_b, b in (("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF)):
        for i in range(n):
            try:
                cap = cv2.VideoCapture(i, b)
            except cv2.error:
                continue
            img = None
            if cap.isOpened():
                for _ in range(15):            # quelques images : laisser l'exposition se régler
                    ok, im = cap.read()
                    if ok:
                        img = im
            cap.release()
            if img is not None:
                src = f"{nom_b}:{i}"
                trouvees.append((src, img.shape[1], img.shape[0]))
                if dossier:
                    os.makedirs(dossier, exist_ok=True)
                    cv2.imwrite(os.path.join(dossier, f"camera_{nom_b}_{i}.jpg"), img)
    return trouvees
