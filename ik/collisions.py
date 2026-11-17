"""
collisions.py : est-ce que le bras (avec la pince ouverte d'un angle donné) touche la TABLE dans une pose ?

    from collisions import verifier_table, pas_pince_ouverte
    r = verifier_table(pas6, marge_mm=5)          # {ok, z_min_mm, piece, garde_mm}

Méthode (exacte pour la table, qui est un plan) :
  - tous les SOMMETS des maillages (tes STL imprimés + servos) sont placés par la cinématique directe complète
    (tous les liens, y compris la mâchoire mobile à l'angle de pince demandé) ;
  - le point le plus bas d'un solide est toujours un de ses sommets : min z sur les sommets = min z exact du bras ;
  - table = plan horizontal z = Z_TABLE, le dessous de la base (le bras est posé sur la table) ;
  - contact si  z_min < Z_TABLE + marge.  La base elle-même n'est pas testée (elle est posée dessus).
Ouverture de pince : angle mesuré DEPUIS la pince fermée (sa butée basse de calibration), en degrés.
Bibliothèques : numpy, xml (via modele_bras), os/sys (stdlib) ; ml_pince/modele_bras.py.
"""
import os
import sys

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
ML = os.path.join(os.path.dirname(ICI), "ml_pince")
if ML not in sys.path:
    sys.path.insert(0, ML)
from modele_bras import IMPRIME, JOINTS, PIECES, URDF, _rpy, lire_urdf, pas_vers_q   # noqa: E402

PAS_PAR_DEG = 4096 / 360


def _lire_sommets(chemin, echelle):
    """STL binaire -> sommets uniques (n, 3) en m."""
    with open(chemin, "rb") as f:
        d = f.read()
    n = int.from_bytes(d[80:84], "little")
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.unique(np.frombuffer(d, rec, count=n, offset=84)["v"].reshape(-1, 3), axis=0).astype(float) * echelle


def _homog(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _rot(axe, q):
    k = np.asarray(axe, float) / np.linalg.norm(axe)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    return T


class ModeleCollision:
    """Charge une fois les sommets de chaque lien (dans le repère du lien)."""

    def __init__(self):
        self.scene = lire_urdf()
        self.joints = {j["child"]: j for j in self.scene["joints"]}
        self.sommets = {}
        cache = {}
        for link, vis in self.scene["links"].items():
            pts = []
            for v in vis:
                cle = v["mesh"]
                if cle not in cache:
                    if cle in IMPRIME:
                        cache[cle] = _lire_sommets(os.path.join(PIECES, IMPRIME[cle] + ".stl"), 0.001)
                    else:
                        cache[cle] = _lire_sommets(os.path.join(os.path.dirname(URDF), "assets", cle + ".stl"), 1.0)
                T = _homog(v["xyz"], v["rpy"])
                pts.append(cache[cle] @ T[:3, :3].T + T[:3, 3])
            if pts:
                self.sommets[link] = np.vstack(pts)
        self.z_table = float(self.sommets[self.scene["root"]][:, 2].min())   # dessous de la base

    def poses_liens(self, pas6):
        """Cinématique directe COMPLÈTE : {lien: 4×4} pour une pose de 6 pas (y compris la mâchoire mobile)."""
        q = dict(zip(JOINTS, pas_vers_q(np.asarray(pas6, float))))
        T = {self.scene["root"]: np.eye(4)}

        def get(l):
            if l not in T:
                j = self.joints[l]
                M = get(j["parent"]) @ _homog(j["xyz"], j["rpy"])
                if j["type"] == "revolute":
                    M = M @ _rot(j["axis"], q[j["name"]])
                T[l] = M
            return T[l]
        for l in self.scene["links"]:
            get(l)
        return T

    def z_min(self, pas6):
        """(z le plus bas du bras hors base, en m ; lien concerné)."""
        T = self.poses_liens(pas6)
        best = (np.inf, None)
        for l, P in self.sommets.items():
            if l == self.scene["root"]:
                continue
            z = (P @ T[l][:3, :3].T + T[l][:3, 3])[:, 2].min()
            if z < best[0]:
                best = (float(z), l)
        return best


_MODELE = None


def modele():
    global _MODELE
    if _MODELE is None:
        _MODELE = ModeleCollision()
    return _MODELE


def verifier_table(pas6, marge_mm=5.0):
    """Le bras dans la pose pas6 (6 pas, pince comprise) reste-t-il au moins marge_mm au-dessus de la table ?"""
    m = modele()
    z, lien = m.z_min(pas6)
    garde = (z - m.z_table) * 1000
    return {"ok": bool(garde >= marge_mm), "z_min_mm": z * 1000, "garde_mm": garde, "piece": lien,
            "z_table_mm": m.z_table * 1000}


def pas_pince_ouverte(ouverture_deg, pas_ferme):
    """Pas du servo 6 pour une pince ouverte de `ouverture_deg` depuis la position fermée `pas_ferme`
    (+pas = ouverture : fermée à la butée basse de calibration)."""
    return int(round(pas_ferme + ouverture_deg * PAS_PAR_DEG))
