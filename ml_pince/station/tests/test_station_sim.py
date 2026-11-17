"""Test sans matériel de la station : appli (fenêtre invisible) + API + client, servos et caméras simulés.
    py tests/test_station_sim.py
Appelle chaque fonction du client comme le ferait un code ML, puis enregistre une capture de la fenêtre
(tests/capture_fenetre.png). Le cadre réel (cadre_inference.json) est sauvegardé avant et remis après.
"""
import os
import shutil
import sys
import tempfile
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)

import numpy as np                                        # noqa: E402
from PySide6.QtCore import QTimer                         # noqa: E402
from PySide6.QtWidgets import QApplication                # noqa: E402

from station import Station, charger_config               # noqa: E402  (ajoute collecte/ au chemin)
import simulation                                         # noqa: E402  (collecte/)
from api_station import lancer_api                        # noqa: E402
from app_station import AppStation                        # noqa: E402
from client_station import StationClient                  # noqa: E402
from pretraitement import FICHIER_CADRE                   # noqa: E402

simulation.FakeSerial.vitesse_main = 4.0                  # la « main » simulée balaie vite les butées
sauvegarde = tempfile.mktemp()
shutil.copy(FICHIER_CADRE, sauvegarde)
cfg = charger_config(sim=True)
cfg["calibration"] = os.path.join(tempfile.mkdtemp(), "calib.json")
st = Station(cfg)
st.demarrer(attendre_s=5)
PORT = 8779
lancer_api(st, PORT)
qa = QApplication(sys.argv)
from app_station import Passeur                           # noqa: E402  (ramène un appel dans le thread Qt)
passeur = Passeur()
w = AppStation(st, PORT)
w.resize(1400, 980)
w.show()
erreurs = []


def verifier(nom, cond, detail=""):
    print(f"  {'OK ' if cond else 'ÉCHEC'} {nom} {detail}")
    if not cond:
        erreurs.append(nom)


def scenario():
    try:
        c = StationClient(f"http://127.0.0.1:{PORT}")
        e = c.etat()
        verifier("etat", e["servos"]["connecte"] and all(v["vivante"] for v in e["cameras"].values()))
        x = c.image(taille_dessus=(60, 42), taille_cote=(123, 52))
        verifier("image format modèle", x["dessus"].shape == (42, 60, 3) and x["cote"].shape == (52, 123, 3)
                 and x["dessus"].dtype == np.float32 and 0 <= x["dessus"].min() and x["dessus"].max() <= 1,
                 f"{x['dessus'].shape} {x['cote'].shape}")
        b = c.image(format="bgr")
        verifier("image format bgr", b["dessus"].shape == (169, 240, 3) and b["cote"].shape == (206, 491, 3))
        r = c.images_brutes()
        verifier("images brutes", r["dessus"].shape == (480, 640, 3), f"écart caméras {r['ecart_ms']:.0f} ms")
        verifier("deplacer_cadre borné", c.deplacer_cadre("dessus", 9999, -50) == [400, 0])
        verifier("cadre_session", c.cadre_session()["dessus"] == [232, 69])
        verifier("filigrane", c.filigrane("W2")["mode"] == "W2" and c.filigrane("auto")["mode"] == "auto")
        # servos simulés calés sur les butées du modèle 3D : la VRAIE origine de la collecte est atteignable
        verifier("pose_origine", c.pose_origine() == {"1": 2007, "2": 882, "3": 3140, "4": 893, "5": 2018, "6": 1424})
        o = c.origine(timeout=40)
        verifier("origine atteinte", o["arrive"] is True, f"pose {o['pose']}")
        cible = [p + 40 for p in c.pose()]
        o = c.aller(cible, timeout=20)
        verifier("aller + attente d'arrivée", o["arrive"] is True, f"pose {o['pose']} cible {cible}")
        verifier("tenir", c.tenir() is True)
        verifier("relacher servo 6", c.relacher([6]) is True and c.etat()["servos"]["couple"][5] is False)
        c.calibration_debut([5])
        time.sleep(4)
        suivi = c.calibration_suivi()
        verifier("calibration suivi", "5" in suivi and suivi["5"]["plage_deg"] > 20, str(suivi.get("5")))
        f = c.calibration_fin(ecrire=True)
        verifier("calibration écrite", f["ecrit"] and f["version"] >= 1, f"v{f.get('version')} alertes {f['alertes']}")
        d = c.capturer(os.path.join(tempfile.mkdtemp(), "capture"))
        verifier("capturer", sorted(os.listdir(d)) == ["capture.json", "cote.png", "cote_brut.png", "dessus.png", "dessus_brut.png"])
        try:
            c.deplacer_cadre("haut", 0, 0)
            verifier("erreur renvoyée au client", False)
        except RuntimeError as ex:
            verifier("erreur renvoyée au client", "haut" in str(ex) or "KeyError" in str(ex), str(ex)[:60])
        verifier("arret_urgence", c.arret_urgence() is True)
    except Exception as ex:
        erreurs.append(repr(ex))
        print("  EXCEPTION", repr(ex))
    finally:
        passeur.appel.emit(lambda _: fin(), None)       # QTimer depuis un autre thread ne se déclencherait pas


def fin():
    w.cb_ref.setChecked(True)
    QTimer.singleShot(700, lambda: (w.grab().save(os.path.join(ICI, "tests", "capture_fenetre.png")), qa.quit()))


QTimer.singleShot(1500, lambda: threading.Thread(target=scenario, daemon=True).start())
qa.exec()
st.arreter()
shutil.copy(sauvegarde, FICHIER_CADRE)
print("RÉSULTAT :", "tout OK" if not erreurs else f"ÉCHECS {erreurs}")
sys.exit(1 if erreurs else 0)
