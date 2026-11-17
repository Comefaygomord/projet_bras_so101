"""
simulation_modele.py : simulateur de la station calé sur les VRAIES butées du bras, calculées sur le modèle 3D.

Le simulateur de la collecte (collecte/simulation.py) a des butées arbitraires, faites pour tester le logiciel
(passage 4095 -> 0, bras non calibré). Ici on les remplace, seulement dans la station, par les butées
mécaniques trouvées sur tes STL (ml_pince/analyse_butees.py -> butees_modele.json), converties en pas :

    pas = 2048 + (q_butée − milieu) · 4096/360        (même convention que modele_bras.py)

Poignet roll : pas de butée mécanique sur le modèle -> limites de l'URDF (comme pour son milieu).
Les servos simulés sont « déjà calibrés » : offset 0, donc position lue = position simulée, et le fichier de
calibration simulé contient ces butées comme limites. Sur le vrai bras, c'est TA calibration qui compte.
Bibliothèques : json/os/time (stdlib) ; collecte/simulation.py, ml_pince/modele_bras.py.
"""
import json
import os
import time

import simulation                                   # collecte/ (ajouté au chemin par station.py)
from feetech import ADDR_OFFSET, encode_sm         # collecte/
from modele_bras import JOINTS, MILIEU_DEG

ML = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAS_PAR_DEG = 4096 / 360


def butees_deg():
    """{joint: (q_min, q_max)} en degrés URDF : modèle 3D, ou limites URDF si pas de butée mécanique."""
    with open(os.path.join(ML, "butees_modele.json"), encoding="utf-8") as f:
        b = json.load(f)
    out = {}
    for j in JOINTS:
        lo, hi = b[j]["q_min_deg"], b[j]["q_max_deg"]
        out[j] = (lo, hi) if lo is not None and hi is not None else tuple(b[j]["urdf_deg"])
    return out


def butees_pas():
    """{id servo: (pas_min, pas_max)}."""
    return {i + 1: tuple(int(round(2048 + (q - MILIEU_DEG[j]) * PAS_PAR_DEG)) for q in butees_deg()[j])
            for i, j in enumerate(JOINTS)}


OBJET = {"pas": None}          # objet simulé entre les mâchoires : la pince ne peut pas se fermer sous ce pas
RAIDEUR_OBJET = 0.6            # charge simulée (%) par pas d'écart consigne − position quand l'objet bloque


def objet_dans_pince(pas=None):
    """Simulation : place (pas = position de contact, ex. 1750) ou retire (None) un objet entre les mâchoires."""
    OBJET["pas"] = pas


class ServoModele(simulation.FakeServo):
    """Servo simulé déjà calibré : offset 0 (position lue = position simulée), départ au milieu (2048).
    Pince (servo 6) : si un objet est placé, la mâchoire s'arrête dessus ; la charge lue vaut alors
    RAIDEUR_OBJET × (position − consigne), comme un asservissement en position qui pousse contre un obstacle."""

    def __init__(self, sid):
        super().__init__(sid)
        self._w16(ADDR_OFFSET, encode_sm(0, 11))
        self.raw = 2048.0
        self.bloque = 0.0

    def step(self):
        super().step()
        self.bloque = 0.0
        objet = OBJET["pas"]
        if self.sid != 6 or objet is None:
            self.entre_machoires = False
            return
        # l'objet n'est ENTRE les mâchoires qu'une fois la pince ouverte au-delà de lui (comme en vrai)
        if self.raw > objet + 20:
            self.entre_machoires = True
        if getattr(self, "entre_machoires", False) and self.mem[40] and self.raw < objet:
            self.bloque = objet - self._r16(42)          # combien la consigne « traverse » l'objet
            self.raw = float(objet)

    def read(self, a, n):
        out = super().read(a, n)
        if self.sid == 6 and self.bloque > 0:
            self._w16(60, int(min(1000, RAIDEUR_OBJET * self.bloque * 10)))   # registre en 0,1 %
            out = bytes(self.mem[a:a + n])
        return out


def activer():
    """À appeler AVANT le démarrage du bus : les servos simulés créés ensuite auront les butées du modèle."""
    simulation.BUTEES = butees_pas()
    simulation.FakeServo = ServoModele
    return simulation.BUTEES


def ecrire_calibration(chemin):
    """Fichier de calibration simulé, complet : offset 0, limites = butées du modèle (format de collecte/calibration.py)."""
    date = time.strftime("%Y-%m-%dT%H:%M:%S")
    servos = {}
    for i, (lo, hi) in butees_pas().items():
        servos[str(i)] = {"articulation": JOINTS[i - 1], "offset": 0, "limite_min": max(0, lo),
                          "limite_max": min(4095, hi), "plage_pas": hi - lo,
                          "plage_degres": round((hi - lo) / PAS_PAR_DEG, 1), "date": date, "version": 1}
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "servos": servos, "historique": [],
                   "source": "butées du modèle 3D (simulation_modele.py)"}, f, indent=2, ensure_ascii=False)
    return chemin
