"""
pretraitement.py : image BRUTE de caméra (640×480) -> image IDENTIQUE en format à celles de dataset_ml.
À utiliser pour l'INFÉRENCE (la station l'appelle pour toi) et pour vérifier le dataset.

    from pretraitement import Pretraitement
    pre = Pretraitement()                              # lit pretraitement.json + cadre_inference.json
    d, c = pre.appliquer(dessus_bgr, cote_bgr)         # 2 images uint8 BGR, tailles 240×169 et 491×206
    x_d = pre.vers_modele(d)                           # float32 RGB [0, 1] (H, W, 3), comme donnees.charger_image
    x_d = pre.vers_modele(d, taille=(60, 42))          # + même redimensionnement que dans ton training

Étapes (image du DESSUS) :
  1. DÉTECTER le vrai filigrane DroidCam présent (texte plus clair que le fond autour, contraste > 25 niveaux de
     gris). Il est incrusté à une position FIXE de l'écran : on le cherche en coordonnées de l'image brute.
     On le GARDE tel quel (pas d'effacement) ;
  2. recadrer : image[y : y + 169, x : x + 240] avec (x, y) = cadre d'inférence ;
  3. passage aller-retour sRGB -> linéaire -> sRGB (identité à l'arrondi près, mais fait dans augmenter.py :
     on le refait pour avoir EXACTEMENT les mêmes valeurs de pixels) ;
  4. coller SEULEMENT le filigrane de synthèse qui manque (choisi à la main : "W1" ou "W2", ou "auto") :
        I' = I·(1 − a) + 255·a,   a = opacité × masque flouté (gaussienne 3×3, σ = 0,6)
     -> l'image a les 2 filigranes, comme TOUTES les images d'entraînement (pas d'indice de session).
     Différence avec l'entraînement : là, le vrai texte avait été effacé puis remplacé par sa version de synthèse.
Image de CÔTÉ : recadrage (2) + aller-retour sRGB (3).

Mode "dataset" (verifier_reproduction) : refait exactement augmenter.py (inpainting dans le cadre, masque de la
session seulement) -> doit redonner dataset_ml pixel pour pixel à partir de dataset/.
Bibliothèques : opencv-python (cv2), numpy, Pillow (redimensionnement identique à donnees.py), json/os (stdlib).
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
PROJET = os.path.dirname(ICI)
FICHIER_PARAMS = os.path.join(ICI, "pretraitement.json")
FICHIER_CADRE = os.path.join(ICI, "cadre_inference.json")
SEUIL_FILIGRANE = 25.0


def _srgb_aller_retour(img_u8):
    """sRGB -> linéaire -> sRGB, avec les formules et arrondis d'augmenter.py (gain 1, exposition 0)."""
    x = img_u8.astype(np.float32) / 255
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    lin = lin * np.ones(3, np.float32)[None, None, :] * (2.0 ** np.zeros(img_u8.shape[:2], np.float32))[..., None]
    lin = np.clip(lin, 0, 1)
    s = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)


class Pretraitement:
    def __init__(self, fichier_params=FICHIER_PARAMS, fichier_cadre=FICHIER_CADRE):
        with open(fichier_params, encoding="utf-8") as f:
            self.p = json.load(f)
        self.fichier_cadre = fichier_cadre
        self.taille = {k: tuple(v) for k, v in self.p["taille_cadre"].items()}          # (largeur, hauteur)
        self.brute = tuple(self.p["image_brute"])
        self.masques, self.doux, self.opacites, self.sessions_fil = [], [], [], []
        for fl in self.p["filigranes"]:
            m = (cv2.imread(os.path.join(PROJET, fl["masque"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            d = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.6)
            self.masques.append(m)
            self.doux.append(d / d.max())
            self.opacites.append(float(fl["opacite"]))
            self.sessions_fil.append(fl["session_observee"])
        # En coordonnées de l'IMAGE BRUTE, pour chaque filigrane (placé au cadre de la session où il a été vu) :
        #   texte  : pixels du texte ;  effacer : texte dilaté de 1 px ;  anneau : bande de 2-6 px autour (le fond)
        w, h = self.brute
        self.noms_fil = [fl["nom"] for fl in self.p["filigranes"]]
        self.texte_brut, self.effacer_brut, self.anneau_brut = [], [], []
        for m, s in zip(self.masques, self.sessions_fil):
            x, y = self.p["cadres_sessions"]["dessus"][s]
            t = np.zeros((h, w), np.uint8)
            t[y:y + m.shape[0], x:x + m.shape[1]] = m
            e = cv2.dilate(t, np.ones((3, 3), np.uint8))
            self.texte_brut.append(t)
            self.effacer_brut.append(e)
            self.anneau_brut.append(cv2.dilate(t, np.ones((5, 5), np.uint8), iterations=2) & ~e)
        self.derniere_detection = []
        self.cadre = self.lire_cadre()

    # ------------------------------------------------------------------ cadre d'inférence
    def lire_cadre(self):
        with open(self.fichier_cadre, encoding="utf-8") as f:
            c = json.load(f)
        self.mode_filigrane = c.get("filigrane", "auto")
        return {"dessus": tuple(c["dessus"]), "cote": tuple(c["cote"])}

    def borner(self, cam, x, y):
        """Garde le cadre DANS l'image brute (taille fixe)."""
        w, h = self.taille[cam]
        return int(min(max(0, x), self.brute[0] - w)), int(min(max(0, y), self.brute[1] - h))

    def definir_cadre(self, cam, x, y, sauver=True):
        self.cadre[cam] = self.borner(cam, x, y)
        if sauver:
            self.sauver_cadre()
        return self.cadre[cam]

    def sauver_cadre(self):
        with open(self.fichier_cadre, encoding="utf-8") as f:
            c = json.load(f)
        c.update(dessus=list(self.cadre["dessus"]), cote=list(self.cadre["cote"]), filigrane=self.mode_filigrane,
                 origine="défini dans la station")
        tmp = self.fichier_cadre + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.fichier_cadre)

    def cadre_session(self, cam, session):
        return tuple(self.p["cadres_sessions"][cam][session])

    # ------------------------------------------------------------------ traitement
    def _a_la_taille(self, img):
        w, h = self.brute
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return img

    def _recadrer(self, img, cam, xy):
        x, y = xy
        w, h = self.taille[cam]
        return img[y:y + h, x:x + w]

    def _incruster(self, img, noms=None):
        """Colle les filigranes de synthèse `noms` (défaut : tous) : I' = I·(1 − a) + 255·a."""
        for n, d, a0 in zip(self.noms_fil, self.doux, self.opacites):
            if noms is not None and n not in noms:
                continue
            a = (d * a0)[..., None]
            img = (img * (1 - a) + 255 * a + 0.5).astype(np.uint8)
        return img

    def contrastes_filigranes(self, img_bgr):
        """Pour chaque filigrane connu : gris moyen sur le texte − gris moyen du fond autour (image brute).
        Mesuré sur les 100 prises : présent 48 à 83, absent −7 à 3  ->  seuil SEUIL_FILIGRANE = 25."""
        g = cv2.cvtColor(self._a_la_taille(img_bgr), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return [float(g[t > 0].mean() - g[a > 0].mean()) for t, a in zip(self.texte_brut, self.anneau_brut)]

    def detecter_filigranes(self, img_bgr):
        """Noms des filigranes réellement présents dans l'image brute (ex. ["W2"])."""
        return [n for n, c in zip(self.noms_fil, self.contrastes_filigranes(img_bgr)) if c > SEUIL_FILIGRANE]

    def dessus(self, img_bgr, cadre=None, filigrane=None):
        """Image du dessus brute (BGR) -> image prétraitée (BGR uint8, 240×169).
        Le VRAI filigrane présent est GARDÉ ; on colle seulement le filigrane de synthèse qui MANQUE.
        filigrane = filigrane(s) À AJOUTER (choix à la main dans l'appli, défaut lu dans cadre_inference.json) :
          "W1" (texte de la session du 13), "W2" (session du 14), "les deux", "aucun",
          "auto" = détecte celui qui est présent et ajoute l'autre.
        self.derniere_detection = filigranes détectés dans l'image (toujours calculé, pour l'affichage)."""
        img = self._a_la_taille(img_bgr)
        mode = filigrane or self.mode_filigrane
        self.derniere_detection = self.detecter_filigranes(img)
        if mode == "auto":
            a_ajouter = [n for n in self.noms_fil if n not in self.derniere_detection]
        else:
            a_ajouter = {"aucun": [], "les deux": list(self.noms_fil)}.get(mode, [mode])
        self.dernier_ajout = a_ajouter
        crop = self._recadrer(img, "dessus", cadre or self.cadre["dessus"])
        return self._incruster(_srgb_aller_retour(crop), a_ajouter)

    def cote(self, img_bgr, cadre=None):
        """Image de côté brute (BGR) -> image prétraitée (BGR uint8, 491×206)."""
        return _srgb_aller_retour(self._recadrer(self._a_la_taille(img_bgr), "cote", cadre or self.cadre["cote"]))

    def appliquer(self, dessus_bgr, cote_bgr):
        return self.dessus(dessus_bgr), self.cote(cote_bgr)

    @staticmethod
    def vers_modele(img_bgr, taille=None):
        """BGR uint8 -> RGB float32 [0, 1], EXACTEMENT comme donnees.charger_image (même redimensionnement Pillow)."""
        im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if taille is not None:
            im = im.resize(tuple(taille), Image.BILINEAR)
        return np.asarray(im, np.float32) / 255.0

    # ------------------------------------------------------------------ reproduction exacte du dataset
    def dessus_mode_dataset(self, img_bgr, session):
        """Comme augmenter.py : recadrage au cadre de la session, puis inpainting du SEUL filigrane de cette session."""
        crop = self._recadrer(self._a_la_taille(img_bgr), "dessus", self.cadre_session("dessus", session))
        k = self.sessions_fil.index(session)
        crop = cv2.inpaint(np.ascontiguousarray(crop), cv2.dilate(self.masques[k], np.ones((3, 3), np.uint8)),
                           3, cv2.INPAINT_TELEA)
        return self._incruster(_srgb_aller_retour(crop))

    def cote_mode_dataset(self, img_bgr, session):
        return self.cote(img_bgr, self.cadre_session("cote", session))


def verifier_reproduction(verbeux=True):
    """Refait dataset_ml/<prise>/{dessus,cote}.png depuis dataset/ (originaux) et compare pixel par pixel.
    Mesure aussi l'écart du mode INFÉRENCE (effacement dans l'image entière) par rapport au dataset."""
    import csv
    pre = Pretraitement()
    ds_ml, ds = os.path.join(PROJET, "dataset_ml"), os.path.join(PROJET, "dataset")
    with open(os.path.join(ds_ml, "manifeste.csv"), encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    identiques, ecarts_inf, detect_ok = 0, [], 0
    for r in lignes:
        src = os.path.join(ds, r["session_origine"], r["prise_origine"])
        bd, bc = cv2.imread(os.path.join(src, "dessus.png")), cv2.imread(os.path.join(src, "cote.png"))
        vd, vc = cv2.imread(os.path.join(ds_ml, r["dessus"])), cv2.imread(os.path.join(ds_ml, r["cote"]))
        s = r["session_origine"]
        ok = np.array_equal(pre.dessus_mode_dataset(bd, s), vd) and np.array_equal(pre.cote_mode_dataset(bc, s), vc)
        identiques += ok
        inf = pre.dessus(bd, pre.cadre_session("dessus", s), "auto").astype(int)
        detect_ok += pre.derniere_detection == [pre.noms_fil[pre.sessions_fil.index(s)]]
        ecarts_inf.append((np.abs(inf - vd).max(), float(np.mean(np.any(inf != vd, axis=2)) * 100),
                           float(np.abs(inf - vd).mean())))
    e = np.array(ecarts_inf)
    if verbeux:
        print(f"mode dataset : {identiques}/{len(lignes)} prises IDENTIQUES pixel pour pixel à dataset_ml")
        print(f"mode inférence : filigrane détecté correctement sur {detect_ok}/{len(lignes)} ; "
              f"{e[:, 1].mean():.2f} % des pixels du dessus diffèrent du dataset, écart moyen {e[:, 2].mean():.4f}/255, "
              f"max {int(e[:, 0].max())}/255 ; image de côté identique")
    return identiques == len(lignes)
