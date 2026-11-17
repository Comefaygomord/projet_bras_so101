"""
client_station.py : piloter la station d'inférence (app_station.py) depuis ton code ML.

    from client_station import demarrer_station
    st = demarrer_station()                      # ouvre la fenêtre (autre processus) si besoin ; sim=True sans matériel
    # (ou StationClient() si la station est déjà ouverte)
    st.origine()                                 # bras à l'origine de la collecte (attend l'arrivée)
    x = st.image(taille_dessus=(60, 42), taille_cote=(123, 52))
    x["dessus"], x["cote"]                       # RGB float32 [0, 1], prétraitées EXACTEMENT comme dataset_ml

Mêmes noms et mêmes arguments que les méthodes de Station (station.py). Chaque appel est une requête HTTP
locale ; une erreur côté station lève une RuntimeError ici avec le message de la station.
Bibliothèques : urllib.request, json, base64 (stdlib), numpy, opencv-python (décodage PNG), Pillow (via
pretraitement.vers_modele : même redimensionnement que donnees.py).
"""
import base64
import json
import os
import sys
import urllib.request

import cv2
import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))
from pretraitement import Pretraitement   # noqa: E402


def _decoder(x):
    """Inverse de api_station.en_json : {"__png__": ...} -> image numpy BGR uint8."""
    if isinstance(x, dict):
        if set(x) == {"__png__"}:
            buf = np.frombuffer(base64.b64decode(x["__png__"]), np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        return {k: _decoder(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_decoder(v) for v in x]
    return x


def demarrer_station(sim=False, port=8770, attendre_s=60.0):
    """Ouvre la fenêtre de la station dans un AUTRE processus (ton code continue) et renvoie un StationClient
    prêt à l'emploi. Si une station tourne déjà sur ce port, la réutilise. st.fermer() ferme la fenêtre
    qu'on a ouverte (le couple n'est pas touché)."""
    import subprocess
    import time
    st = StationClient(f"http://127.0.0.1:{port}")
    try:
        st.etat()
        return st                                            # déjà lancée
    except ConnectionError:
        pass
    cmd = [sys.executable, os.path.join(ICI, "app_station.py"), "--port-api", str(port)] + (["--sim"] if sim else [])
    st.processus = subprocess.Popen(cmd, cwd=ICI)
    fin = time.time() + attendre_s
    while time.time() < fin:
        if st.processus.poll() is not None:
            raise RuntimeError(f"la station s'est arrêtée au démarrage (code {st.processus.returncode})")
        try:
            st.etat()
            return st
        except ConnectionError:
            time.sleep(0.5)
    raise TimeoutError(f"la station ne répond pas après {attendre_s} s")


class StationClient:
    def __init__(self, url="http://127.0.0.1:8770", timeout=300.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.processus = None

    def fermer(self):
        """Ferme la fenêtre de la station SI elle a été ouverte par demarrer_station()."""
        if self.processus is not None and self.processus.poll() is None:
            self.processus.terminate()
            self.processus.wait(10)

    def _appel(self, nom, **kw):
        req = urllib.request.Request(f"{self.url}/api/{nom}", data=json.dumps(kw).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                rep = json.load(r)
        except OSError as e:
            raise ConnectionError(f"station injoignable ({e}) : lance `py pipeline.py station`") from e
        if not rep["ok"]:
            raise RuntimeError(f"station : {rep['erreur']}")
        return _decoder(rep["resultat"])

    # ---------------------------------------------------------------- images
    def image(self, taille_dessus=None, taille_cote=None, format="modele"):
        """Les 2 images prétraitées. format "modele" : RGB float32 [0, 1] (redimensionnées si tailles données) ;
        "bgr" : uint8 BGR 240×169 / 491×206 (comme les PNG de dataset_ml)."""
        r = self._appel("image")
        if format == "modele":
            r["dessus"] = Pretraitement.vers_modele(r["dessus"], taille_dessus)
            r["cote"] = Pretraitement.vers_modele(r["cote"], taille_cote)
        return r

    def images_brutes(self):
        """Images 640×480 BGR non traitées, prises au même instant."""
        return self._appel("images_brutes")

    def capturer(self, dossier=None):
        return self._appel("capturer", dossier=dossier)

    # ---------------------------------------------------------------- cadre / filigrane
    def cadre(self):
        return self._appel("cadre")

    def deplacer_cadre(self, cam, x, y):
        return self._appel("deplacer_cadre", cam=cam, x=x, y=y)

    def cadre_session(self, session=None):
        return self._appel("cadre_session", session=session)

    def filigrane(self, mode=None):
        return self._appel("filigrane", mode=mode)

    # ---------------------------------------------------------------- bras
    def pose(self):
        return self._appel("pose")

    def pose_origine(self):
        return self._appel("pose_origine")

    def aller(self, pose, attendre=True, timeout=30.0):
        return self._appel("aller", pose=pose, attendre=attendre, timeout=timeout)

    def origine(self, attendre=True, timeout=30.0):
        return self._appel("origine", attendre=attendre, timeout=timeout)

    def tenir(self):
        return self._appel("tenir")

    def relacher(self, servos=None):
        return self._appel("relacher", servos=servos)

    def arret_urgence(self):
        return self._appel("arret_urgence")

    # ---------------------------------------------------------------- calibration
    def calibration_debut(self, servos="tous"):
        return self._appel("calibration_debut", servos=servos)

    def calibration_suivi(self):
        return self._appel("calibration_suivi")

    def calibration_fin(self, ecrire=False):
        return self._appel("calibration_fin", ecrire=ecrire)

    # ---------------------------------------------------------------- saisie (cinématique inverse)
    def limites(self):
        return self._appel("limites")

    def planifier_saisie(self, pince, ouverture_deg=60.0, marge_table_mm=3.0, roll_pas=None):
        return self._appel("planifier_saisie", pince=[float(v) for v in pince], ouverture_deg=ouverture_deg,
                           marge_table_mm=marge_table_mm, roll_pas=roll_pas)

    def saisir(self, pince, seuil_charge_pct=30.0, attente_s=3.0, relacher_a_la_fin=True, ouverture_deg=60.0,
               marge_table_mm=3.0, executer=True):
        return self._appel("saisir", pince=[float(v) for v in pince], seuil_charge_pct=seuil_charge_pct,
                           attente_s=attente_s, relacher_a_la_fin=relacher_a_la_fin, ouverture_deg=ouverture_deg,
                           marge_table_mm=marge_table_mm, executer=executer)

    def pincer(self, seuil_charge_pct=30.0):
        return self._appel("pincer", seuil_charge_pct=seuil_charge_pct)

    def ouvrir_pince(self, ouverture_deg=60.0):
        return self._appel("ouvrir_pince", ouverture_deg=ouverture_deg)

    # ---------------------------------------------------------------- état
    def etat(self):
        return self._appel("etat")
