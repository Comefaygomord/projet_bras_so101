"""Test sans matériel du logiciel complet (servos + caméras simulés, fenêtre Qt invisible).
    py tests/test_app_sim.py
Déroule : calibration complète -> origine -> 2 prises -> suppression -> recalibration servo 5 -> arrêt d'urgence.
"""
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ICI)

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import app as A  # noqa: E402
import simulation  # noqa: E402

simulation.FakeSerial.vitesse_main = 4.0     # la « main » simulée balaie vite les butées
def faux_dialogue(nom):
    def f(parent, titre, texte, boutons=QMessageBox.Ok, *a, **k):
        print(f"  [{nom}] {texte[:110]!r}")
        return QMessageBox.Yes if boutons & QMessageBox.Yes else QMessageBox.Ok
    return staticmethod(f)


for nom in ("question", "warning", "information", "critical"):   # répond Oui/OK à toutes les boîtes
    setattr(QMessageBox, nom, faux_dialogue(nom))

tmp = tempfile.mkdtemp()
cfg = json.load(open(os.path.join(ICI, "config.json"), encoding="utf-8"))
cfg.update(port="SIM", camera_dessus="SIM", camera_cote="SIM",
           dataset=os.path.join(tmp, "dataset"), calibration=os.path.join(tmp, "calib.json"))
qa = QApplication(sys.argv)
w = A.App(cfg)
w.resize(1280, 950)
w.show()


def attendre(cond, t=10, msg=""):
    fin = time.time() + t
    while time.time() < fin:
        qa.processEvents()
        if cond():
            return
        time.sleep(0.02)
    s = w.bus.snapshot()
    print("DEBUG", w.dernier_msg, w.etat, s["couple"], {i: (t or {}).get("pos") for i, t in s["telem"].items()}, w.b_photo.toolTip())
    raise AssertionError("timeout : " + msg)


def pause(t):
    attendre(lambda: False, t) if False else None
    fin = time.time() + t
    while time.time() < fin:
        qa.processEvents()
        time.sleep(0.02)


attendre(lambda: w.bus.snapshot()["connecte"] and all(c.vivante() for c in w.cams.values()), msg="connexion")
print("connecté, freq servos", round(w.bus.snapshot()["freq"]), "Hz")
assert not w.b_photo.isEnabled(), "photo doit être bloquée tant que non calibré"
print("bandeau :", w.bandeau.text())

# ---------------- 1. calibration complète
d = A.DialogueCalibration(w, 5)
assert d.choix.currentData() == "tous"
d.commencer()
attendre(lambda: d.en_cours, msg="calib_debut")
pause(2.5)
d.valider()
attendre(lambda: d.result() != 0, msg="écriture calibration")
assert w.calib.est_complete() and w.calib.version == 1
fs = w.bus.bus.ser
for i, s in fs.servos.items():
    mid_raw = ((s.lo + s.hi) / 2)
    lu = round(mid_raw - s.offset) % 4096
    print(f"  servo {i} : milieu physique lu = {lu}  limites {s._r16(9)}..{s._r16(11)}")
    assert abs(lu - 2048) <= 40, "le milieu physique doit être lu ~2048"

# ---------------- 2. origine
w.bus.submit("tenir").result(2)
pause(0.5)
w.definir_origine()
attendre(lambda: w.ds.origine() is not None)
print("origine :", w.ds.origine())


def une_prise():
    w.aller_origine()
    attendre(lambda: w.b_photo.isEnabled(), 15, "photo activée à l'origine : " + w.b_photo.toolTip())
    w.photo()
    attendre(lambda: w.etat == A.POSITIONNEMENT, 5, "relâchement après photo")
    assert not any(w.bus.snapshot()["couple"].values()), "couple doit être coupé après la photo"
    pause(0.5)
    w.enregistrer_pose()
    assert w.etat == A.LIBRE


une_prise()
une_prise()
s, t = w.ds.compteurs()
print("compteurs :", s, t)
assert (s, t) == (2, 2)
p = w.ds.prises()[-1]
print("fichiers :", sorted(os.listdir(p)))
info = json.load(open(os.path.join(p, "prise.json"), encoding="utf-8"))
print("écart caméras (ms) :", info["ecart_cameras_ms"], " écart origine max :", info["ecart_origine_max_pas"],
      " pose finale servo 1 :", info["pose_finale"]["1"])
assert {"dessus.png", "cote.png", "prise.json"} <= set(os.listdir(p))

w.supprimer_derniere()
assert w.ds.compteurs() == (1, 1)
print(open(os.path.join(cfg["dataset"], "index.csv"), encoding="utf-8").read())

# ---------------- 3. recalibration du servo 5 seul
d = A.DialogueCalibration(w, 5)
assert d.choix.currentData() == 5
d.commencer()
attendre(lambda: d.en_cours)
snap = w.bus.snapshot()
assert not snap["couple"][5] and snap["couple"][1], "seul le servo 5 doit être relâché"
pause(2.0)
d.valider()
attendre(lambda: d.result() != 0)
assert w.calib.version == 2
print("historique :", [(h["version"], h["servo"]) for h in w.calib.data["historique"]][-3:])

# ---------------- 4. arrêt d'urgence
w.bus.submit("tenir").result(2)
w.arret_urgence()
pause(0.3)
assert not any(w.bus.snapshot()["couple"].values())

pause(0.3)
w.grab().save(os.path.join(tmp, "capture.png"))
print("capture :", os.path.join(tmp, "capture.png"))
w.close()
print("TOUT OK")
