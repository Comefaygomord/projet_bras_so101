#!/usr/bin/env python3
"""
analyse_butees.py : trouve les butées MÉCANIQUES de chaque joint sur le modèle 3D (tes STL imprimés + servos),
en déduit le milieu, et le compare à ta calibration (2048 = milieu entre tes 2 butées réelles).

Méthode (pour chaque joint j) :
  1. Pièces FIXES   = le link parent + tous ses ancêtres (exprimés dans le repère du parent, joints amont à 0).
     Pièce MOBILE   = le link enfant seul (c'est lui qui vient taper).
  2. Les pièces fixes sont « voxelisées » (grille de cubes de 1 mm) : un voxel est plein si son centre est
     DANS le solide. Test intérieur = règle de parité (ray casting) : on lance un rayon vertical par colonne,
     on trie les z où il traverse un triangle ; entre la 1re et la 2e traversée on est dedans, etc.
  3. On tire ~40 000 points sur la surface de la pièce mobile (tirage proportionnel à l'aire des triangles).
  4. On tourne la pièce mobile de q autour de l'axe du joint, par pas de 0,5°, dans les deux sens à partir de 0 :
         p(q) = T_origin · R(axe, q) · p_link
     et on compte les points qui entrent de plus de PROF = 2 mm dans la matière. Les points à moins de PROF mm de la matière à q = 0 (vis, palier,
     palonnier du servo : pièces assemblées qui se chevauchent un peu) sont ignorés.
  5. Butée = premier q où plus de SEUIL nouveaux points pénètrent.
  milieu modèle  q_mid = (q_min + q_max)/2 ;  plage modèle = q_max − q_min, à comparer à ta plage mesurée.

Bibliothèques : numpy (tout le calcul), xml.etree.ElementTree (URDF), json (stdlib).
Limites (honnêtement) : le modèle ignore les câbles, le jeu mécanique et le fait que tu aies pu bouger
d'autres joints pendant la calibration. Le poignet roll n'a pas de butée mécanique (seulement le câble).
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modele_bras import IMPRIME, JOINTS, PIECES, PROJET, URDF, lire_urdf   # noqa: E402

VOX = 0.001          # taille des voxels : 1 mm
PAS_DEG = 0.5
PROF = 2             # profondeur de pénétration exigée (voxels = mm) : les contacts affleurants ne comptent pas
SEUIL = 25           # nb de nouveaux points dans la matière pour dire « contact » (≈ 25 mm² de surface)
N_POINTS = 40000
CALIB = os.path.join(PROJET, "bras", "calibration_bras.json")


# ------------------------------------------------------------------ outils géométriques
def rpy(r, p, y):
    """Rotation URDF R = Rz(y)·Ry(p)·Rx(r)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def homog(xyz, r):
    T = np.eye(4); T[:3, :3] = rpy(*r); T[:3, 3] = xyz
    return T


def rot_axe(axe, q):
    """Rodrigues : R = I + sin q K + (1 − cos q) K²."""
    k = np.asarray(axe, float); k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    T = np.eye(4); T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    return T


def lire_stl(path):
    """STL binaire -> triangles (n, 3, 3) float64."""
    with open(path, "rb") as f:
        d = f.read()
    n = int.from_bytes(d[80:84], "little")
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(d, rec, count=n, offset=84)["v"].astype(float)


def triangles_link(scene, link):
    """Triangles d'un link, dans le repère du link (m)."""
    out = []
    for v in scene["links"][link]:
        cle = v["mesh"]
        if cle in IMPRIME:
            tri = lire_stl(os.path.join(PIECES, IMPRIME[cle] + ".stl")) * 0.001
        else:
            tri = lire_stl(os.path.join(os.path.dirname(URDF), "assets", cle + ".stl"))
        T = homog(v["xyz"], v["rpy"])
        out.append(tri @ T[:3, :3].T + T[:3, 3])
    return out                       # liste : un solide par pièce (parité calculée pièce par pièce)


def transformer(tris, T):
    return [t @ T[:3, :3].T + T[:3, 3] for t in tris]


# ------------------------------------------------------------------ voxelisation par parité
class Voxels:
    def __init__(self, solides, marge=0.01):
        allv = np.concatenate([s.reshape(-1, 3) for s in solides])
        self.o = allv.min(0) - marge
        self.n = np.ceil((allv.max(0) + marge - self.o) / VOX).astype(int)
        self.g = np.zeros(self.n, bool)
        for s in solides:
            self.g |= self._parite(s)
        # érodé = points à plus de PROF mm sous la surface ; dilaté = à moins de PROF mm de la matière
        boule = ndimage.generate_binary_structure(3, 1)
        self.erode = ndimage.binary_erosion(self.g, boule, iterations=PROF)
        self.dilate = ndimage.binary_dilation(self.g, boule, iterations=PROF)

    def _parite(self, tri):
        nx, ny, nz = self.n
        # coordonnées xy en unités de voxel (centres des colonnes = entiers + 0,5 ; petit décalage anti-arête)
        P = (tri - self.o) / VOX
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        i0 = np.clip(np.ceil(x.min(1) - 0.5 - 1e-7), 0, nx - 1).astype(int)
        i1 = np.clip(np.floor(x.max(1) - 0.5 - 1e-7), -1, nx - 1).astype(int)
        j0 = np.clip(np.ceil(y.min(1) - 0.5 - 1e-7), 0, ny - 1).astype(int)
        j1 = np.clip(np.floor(y.max(1) - 0.5 - 1e-7), -1, ny - 1).astype(int)
        ci, cj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
        cnt = ci * cj
        t = np.repeat(np.arange(len(tri)), cnt)                 # 1 ligne par (triangle, colonne candidate)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ii = i0[t] + k // np.maximum(cj[t], 1)
        jj = j0[t] + k % np.maximum(cj[t], 1)
        px, py = ii + 0.5 + 1.3e-6, jj + 0.5 + 0.7e-6
        # coordonnées barycentriques 2D du centre de colonne dans le triangle projeté
        x0, y0, x1, y1, x2, y2 = x[t, 0], y[t, 0], x[t, 1], y[t, 1], x[t, 2], y[t, 2]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(det) > 1e-12
        det = np.where(ok, det, 1)
        a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
        b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
        c = 1 - a - b
        dedans = ok & (a >= 0) & (b >= 0) & (c >= 0)
        zh = (a * z[t, 0] + b * z[t, 1] + c * z[t, 2])[dedans]
        col = (ii * ny + jj)[dedans]
        # par colonne : trier les z d'impact, remplir entre impacts 1-2, 3-4...
        g = np.zeros((nx * ny, nz), bool)
        ordre = np.lexsort((zh, col))
        col, zh = col[ordre], zh[ordre]
        debut = np.r_[0, np.flatnonzero(np.diff(col)) + 1]
        fin = np.r_[debut[1:], len(col)]
        for d0, d1 in zip(debut, fin):
            zs = zh[d0:d1]
            if len(zs) % 2:             # maillage pas fermé dans cette colonne : on ignore la colonne
                continue
            for za, zb in zip(zs[0::2], zs[1::2]):
                g[col[d0], max(0, int(np.ceil(za - 0.5))):max(0, int(np.floor(zb - 0.5)) + 1)] = True
        return g.reshape(nx, ny, nz)

    def dedans(self, pts, grille="erode"):
        G = getattr(self, grille)
        idx = np.floor((pts - self.o) / VOX).astype(int)
        ok = np.all((idx >= 0) & (idx < self.n), axis=1)
        r = np.zeros(len(pts), bool)
        r[ok] = G[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return r


def echantillonner(solides, n, rng):
    """Points uniformes sur la surface (proportionnel à l'aire) : p = v0 + u(v1−v0) + v(v2−v0), u+v ≤ 1."""
    tri = np.concatenate(solides)
    aire = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    k = rng.choice(len(tri), n, p=aire / aire.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    t = tri[k]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


# ------------------------------------------------------------------ analyse
def analyser(ecrire=True, verbeux=True):
    """Cherche les butées de chaque joint sur le modèle 3D. Renvoie {joint: {q_min_deg, q_max_deg, milieu_deg, ...}}.
    ecrire=True : écrit butees_modele.json. Réglages : constantes du module (PROF, PAS_DEG, SEUIL, N_POINTS)."""
    scene = lire_urdf()
    J = {j["name"]: j for j in scene["joints"]}
    par_enfant = {j["child"]: j for j in scene["joints"]}
    rng = np.random.default_rng(0)
    with open(CALIB, encoding="utf-8") as f:
        calib = json.load(f)["servos"]

    res = {}
    for i, nom in enumerate(JOINTS, start=1):
        j = J[nom]
        # pièces fixes : parent + ancêtres, ramenés dans le repère du parent (joints amont à q = 0)
        fixes, T, l = [], np.eye(4), j["parent"]
        while True:
            fixes += transformer(triangles_link(scene, l), np.linalg.inv(T))
            if l not in par_enfant:
                break
            jp = par_enfant[l]
            T = homog(jp["xyz"], jp["rpy"]) @ T       # repère du grand-parent -> parent (q = 0)
            l = jp["parent"]
        vox = Voxels(fixes)
        pts = echantillonner(triangles_link(scene, j["child"]), N_POINTS, rng)
        T0 = homog(j["xyz"], j["rpy"])
        P = np.c_[pts, np.ones(len(pts))].T

        def penetres(q, grille="erode"):
            M = T0 @ rot_axe(j["axis"], q)
            return vox.dedans((M @ P)[:3].T, grille)

        base = penetres(0.0, "dilate")                          # chevauchements d'assemblage, ignorés
        butee = {}
        for sens in (-1, 1):
            q = 0.0
            butee[sens] = None
            while abs(q) < np.radians(190):
                q += sens * np.radians(PAS_DEG)
                if (penetres(q) & ~base).sum() > SEUIL:
                    butee[sens] = q - sens * np.radians(PAS_DEG)   # dernier angle libre
                    break
        qmin, qmax = butee[-1], butee[1]
        mes = calib[str(i)]["plage_degres"]
        r = {"q_min_deg": None if qmin is None else round(float(np.degrees(qmin)), 1),
             "q_max_deg": None if qmax is None else round(float(np.degrees(qmax)), 1),
             "urdf_deg": [round(float(np.degrees(j["lower"])), 1), round(float(np.degrees(j["upper"])), 1)],
             "plage_mesuree_deg": mes, "points_base": int(base.sum())}
        if qmin is not None and qmax is not None:
            r["milieu_deg"] = round(float(np.degrees((qmin + qmax) / 2)), 1)
            r["plage_modele_deg"] = round(float(np.degrees(qmax - qmin)), 1)
        res[nom] = r
        if verbeux:
            print(f"{nom:14s} butées modèle [{r['q_min_deg']}, {r['q_max_deg']}]°  milieu {r.get('milieu_deg')}°  "
                  f"plage modèle {r.get('plage_modele_deg')}° vs mesurée {mes}°   (URDF {r['urdf_deg']}, "
                  f"{r['points_base']} pts ignorés)")
    if ecrire:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "butees_modele.json"), "w") as f:
            json.dump(res, f, indent=2)
    return res


def main():
    analyser()


if __name__ == "__main__":
    main()
