"""
donnees.py : pipeline DONNÉES  (dataset_ml/manifeste.csv -> tableaux numpy prêts pour un modèle).

    from donnees import charger, Normaliseur
    tr = charger("train")                       # dict : ids, dessus (N,H,W,3), cote (N,H,W,3), Y (N,9), pas (N,6)
    va = charger("val")
    norm = Normaliseur.ajuster(tr["Y"])         # statistiques calculées sur le TRAIN seulement
    Yn = norm.encoder(tr["Y"])                  # ce que le modèle apprend
    Y_mm = norm.decoder(sortie_du_modele)       # retour en mm + d, u unitaires et perpendiculaires

Étapes pour une prise :
  1. lecture du PNG (Pillow) -> RGB uint8 ;
  2. redimensionnement optionnel (Pillow, filtre BILINEAR) à `taille_dessus` / `taille_cote` = (largeur, hauteur) ;
  3. conversion float32 dans [0, 1] :  x = pixel / 255.
Les 2 caméras n'ont pas la même taille (dessus 240×169, côté 491×206) : elles restent dans 2 tableaux séparés.

Cible Y = [x, y, z (mm), dx, dy, dz, ux, uy, uz]  (p, direction des doigts d, direction des mâchoires u).
Normalisation (Normaliseur) :
  position    : z-score   x̃ = (x − μ) / σ   (μ, σ par axe, sur le train)  -> le réseau apprend des valeurs ~N(0, 1)
  orientation : d et u laissés tels quels (déjà unitaires, composantes dans [−1, 1]) ;
                au décodage : Gram-Schmidt (modele_bras.orthonormer) -> d̂ unitaire, û unitaire et ⟂ d̂.

Pour PyTorch : torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(Yn)) suffit (X en (N, C, H, W) :
utiliser `canaux_en_premier`).
Bibliothèques : numpy, Pillow (PIL.Image), csv/json/os (stdlib).
"""
import csv
import json
import os

import numpy as np
from modele_bras import CIBLE, DATASET, orthonormer
from PIL import Image


def lire_manifeste(split=None, dossier=DATASET):
    """Lignes du manifeste (dicts), filtrées par split ("train", "val" ou None = tout)."""
    with open(os.path.join(dossier, "manifeste.csv"), encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return [r for r in lignes if split is None or r["split"] == split]


def charger_image(chemin, taille=None):
    """PNG -> float32 (H, W, 3) dans [0, 1]. taille = (largeur, hauteur) ou None (taille d'origine)."""
    im = Image.open(chemin).convert("RGB")
    if taille is not None:
        im = im.resize(taille, Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0


def charger(split=None, taille_dessus=None, taille_cote=None, dossier=DATASET):
    """Charge un split en mémoire (100 prises : quelques dizaines de Mo, pas besoin de streaming)."""
    lignes = lire_manifeste(split, dossier)
    return {
        "ids": [r["id"] for r in lignes],
        "dessus": np.stack([charger_image(os.path.join(dossier, r["dessus"]), taille_dessus) for r in lignes]),
        "cote": np.stack([charger_image(os.path.join(dossier, r["cote"]), taille_cote) for r in lignes]),
        "Y": np.array([[float(r[k]) for k in CIBLE] for r in lignes], np.float32),
        "pas": np.array([[int(r[f"pas_{i}"]) for i in range(1, 7)] for r in lignes], np.float32),
    }


def canaux_en_premier(X):
    """(N, H, W, C) -> (N, C, H, W), le format de PyTorch."""
    return np.ascontiguousarray(np.transpose(X, (0, 3, 1, 2)))


class Normaliseur:
    """z-score sur la position, orientation (d, u) inchangée. À ajuster sur le TRAIN uniquement, puis sauvegarder
    avec le modèle (sinon impossible de redécoder ses sorties)."""

    def __init__(self, moyenne, ecart_type):
        self.moyenne = np.asarray(moyenne, np.float32)
        self.ecart_type = np.asarray(ecart_type, np.float32)

    @classmethod
    def ajuster(cls, Y):
        Y = np.asarray(Y, np.float32)
        return cls(Y[:, :3].mean(0), Y[:, :3].std(0) + 1e-6)

    def encoder(self, Y):
        Y = np.array(Y, np.float32)
        Y[:, :3] = (Y[:, :3] - self.moyenne) / self.ecart_type
        return Y

    def decoder(self, Yn):
        Y = np.array(Yn, np.float32)
        Y = np.atleast_2d(Y)
        Y[:, :3] = Y[:, :3] * self.ecart_type + self.moyenne
        if Y.shape[1] >= 9:
            d, u = orthonormer(Y[:, 3:6], Y[:, 6:9])
            Y[:, 3:6], Y[:, 6:9] = d, u
        else:
            Y[:, 3:6] /= np.linalg.norm(Y[:, 3:6], axis=1, keepdims=True) + 1e-9
        return Y

    def sauver(self, chemin):
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump({"moyenne_mm": self.moyenne.tolist(), "ecart_type_mm": self.ecart_type.tolist()}, f, indent=2)

    @classmethod
    def charger(cls, chemin):
        with open(chemin, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["moyenne_mm"], d["ecart_type_mm"])


def verifier_dataset(verbeux=True, dossier=DATASET):
    """Contrôle dataset_ml : images présentes et tailles, split, cibles du manifeste = recalcul depuis les pas,
    milieux du manifeste = ceux de modele_bras.py. Renvoie {ok, problemes, n_train, n_val, tailles}."""
    from modele_bras import MILIEU_DEG, pince_depuis_pas
    lignes = lire_manifeste(dossier=dossier)
    problemes, tailles = [], {"dessus": set(), "cote": set()}
    for r in lignes:
        for cam in ("dessus", "cote"):
            chemin = os.path.join(dossier, r[cam])
            if not os.path.exists(chemin):
                problemes.append(f"{r['id']} : {r[cam]} manquant")
            else:
                tailles[cam].add(Image.open(chemin).size)
    Y = np.array([[float(r[k]) for k in CIBLE] for r in lignes])
    P = np.array([[int(r[f"pas_{i}"]) for i in range(1, 7)] for r in lignes])
    ecart = np.abs(pince_depuis_pas(P) - Y)
    if ecart[:, :3].max() > 0.01 or ecart[:, 3:].max() > 1e-4 or len(CIBLE) != 9:
        problemes.append(f"cibles du manifeste ≠ recalcul (écart max {ecart.max():.4g}) : pipeline.cibles()")
    with open(os.path.join(dossier, "manifeste_meta.json"), encoding="utf-8") as f:
        if json.load(f)["milieux_deg"] != MILIEU_DEG:
            problemes.append("milieux de manifeste_meta.json ≠ modele_bras.py : pipeline.cibles()")
    n = {s: sum(r["split"] == s for r in lignes) for s in ("train", "val")}
    if verbeux:
        print(f"{len(lignes)} prises | train {n['train']} / val {n['val']}")
        print(f"tailles images : dessus {sorted(tailles['dessus'])}  côté {sorted(tailles['cote'])}")
        for k, v in zip(CIBLE, Y.T):
            print(f"  {k:5s} min {v.min():9.3f}  médiane {np.median(v):9.3f}  max {v.max():9.3f}")
        print("OK" if not problemes else "PROBLÈMES :\n  " + "\n  ".join(problemes))
    return {"ok": not problemes, "problemes": problemes, "n_train": n["train"], "n_val": n["val"],
            "tailles": {k: sorted(v) for k, v in tailles.items()}}
