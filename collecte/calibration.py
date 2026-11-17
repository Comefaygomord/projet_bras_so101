"""
calibration.py : maths de la calibration (mêmes formules que bras/calibrer_bras.py) + fichier d'historique.

Rappel : position lue = position brute du capteur - Homing_Offset.
On veut que le milieu physique m de la plage soit lu 2048 :
    offset_nouveau = offset_ancien + (m - 2048)       (ramené dans [-2047, 2047])
    limites        = 2048 -/+ plage/2
"""
import json
import os
from datetime import datetime

from feetech import CENTER, DEG_PER_STEP, STEPS

NOMS = {1: "base (rotation)", 2: "épaule", 3: "coude", 4: "poignet (flexion)",
        5: "poignet (rotation)", 6: "pince"}


class Tracker:
    """Suit min/max d'un servo en « déroulant » le passage 4095 -> 0 (unwrapping) :
    chaque saut de plus d'un demi-tour entre deux lectures est interprété comme un passage par 0."""

    def __init__(self, first):
        self.last = first
        self.unwrapped = first
        self.min = self.max = first

    def update(self, raw):
        d = raw - self.last
        if d > STEPS // 2:
            d -= STEPS
        elif d < -STEPS // 2:
            d += STEPS
        self.unwrapped += d
        self.last = raw
        self.min = min(self.min, self.unwrapped)
        self.max = max(self.max, self.unwrapped)

    @property
    def span(self):
        return self.max - self.min

    @property
    def mid(self):
        return ((self.min + self.max) // 2) % STEPS


def calculer(sid, tracker, ancien_offset):
    """Renvoie le dict de calibration d'un servo à partir de ce qu'a mesuré le Tracker."""
    raw_mid = (tracker.mid + ancien_offset) % STEPS            # milieu en position brute du capteur
    new_off = ((raw_mid - CENTER + STEPS // 2) % STEPS) - STEPS // 2
    new_off = max(-2047, min(2047, new_off))
    half = (tracker.span + 1) // 2
    return {
        "servo": sid,
        "articulation": NOMS.get(sid, "?"),
        "min_mesure": tracker.min % STEPS, "max_mesure": tracker.max % STEPS,
        "plage_pas": tracker.span, "plage_degres": round(tracker.span * DEG_PER_STEP, 1),
        "milieu_mesure": tracker.mid,
        "ancien_offset": ancien_offset, "offset": new_off,
        "limite_min": max(0, CENTER - half), "limite_max": min(STEPS - 1, CENTER + half),
    }


class CalibrationStore:
    """Fichier JSON :
    {"version": 3,
     "servos": {"5": {offset, limite_min, limite_max, plage_degres, date, version}, ...},
     "historique": [{version, date, servo, ancien_offset, offset, plage_degres, ancienne_plage_degres}, ...]}
    Le bras est « calibré » quand les 6 servos ont une entrée écrite par CE logiciel
    (on ne fait pas confiance aux anciens calibration_bras*.json)."""

    def __init__(self, path, ids):
        self.path, self.ids = path, list(ids)
        self.data = {"version": 0, "servos": {}, "historique": []}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    @property
    def version(self):
        return self.data["version"]

    def est_complete(self):
        return all(str(i) in self.data["servos"] for i in self.ids)

    def manquants(self):
        return [i for i in self.ids if str(i) not in self.data["servos"]]

    def ancienne_plage(self, sid):
        s = self.data["servos"].get(str(sid))
        return None if s is None else s["plage_degres"]

    def avertissements(self, resultats, seuil_deg=10.0):
        """Liste de phrases à montrer AVANT d'écrire dans les servos."""
        msg = []
        for r in resultats:
            if r["plage_degres"] < 20:
                msg.append(f"Servo {r['servo']} : seulement {r['plage_degres']}° de plage. Tu l'as bien amené aux 2 butées ?")
            old = self.ancienne_plage(r["servo"])
            if old is not None and abs(old - r["plage_degres"]) > seuil_deg:
                msg.append(f"Servo {r['servo']} : plage {r['plage_degres']}° contre {old}° à la dernière calibration "
                           f"(écart > {seuil_deg}°).")
        return msg

    def enregistrer(self, resultats):
        """À appeler APRÈS écriture réussie dans les servos. Incrémente la version."""
        date = datetime.now().isoformat(timespec="seconds")
        self.data["version"] += 1
        v = self.data["version"]
        for r in resultats:
            sid = str(r["servo"])
            self.data["historique"].append({
                "version": v, "date": date, "servo": r["servo"],
                "ancien_offset": r["ancien_offset"], "offset": r["offset"],
                "plage_degres": r["plage_degres"], "ancienne_plage_degres": self.ancienne_plage(r["servo"]),
            })
            self.data["servos"][sid] = {k: r[k] for k in ("articulation", "offset", "limite_min", "limite_max",
                                                          "plage_pas", "plage_degres")}
            self.data["servos"][sid].update(date=date, version=v)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)
        return v
