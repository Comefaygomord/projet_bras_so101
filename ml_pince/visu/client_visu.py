"""
client_visu.py : envoyer au visualiseur (ml_pince/visu/serveur.py) les PINCES prédites par ton modèle.

    pince = [x, y, z (mm), dx, dy, dz, ux, uy, uz]   (bout du servo 5, direction des doigts, direction des mâchoires :
                                                      colonnes x_mm..uz du manifeste.csv)

    import sys; sys.path.insert(0, "C:/Users/faygo/Projects/Robo/projet_bras_so101/ml_pince/visu")
    from client_visu import VisuPince
    visu = VisuPince()
    visu.effacer()
    visu.envoyer_lot(ids_val, pred_val, info=f"epoch {e}")      # pred_val (N, 9) : numpy, torch ou liste
    visu.poser(pred=[250, 60, 110, 0.3, 0.1, -0.95, 0, 1, 0])   # une pince libre, hors dataset

d et u n'ont pas besoin d'être unitaires ni perpendiculaires : le serveur les orthonormalise (Gram-Schmidt).
Une ancienne pince à 6 valeurs est encore acceptée (mâchoires alors orientées par convention).
Si le serveur n'est pas lancé : un seul avertissement, le training continue.
Bibliothèques : urllib.request + json (stdlib).
"""
import json
import urllib.request


def _liste6(v):
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().cpu()
    if hasattr(v, "tolist"):
        v = v.tolist()
    v = [float(x) for x in v]
    if len(v) not in (6, 9):
        raise ValueError(f"une pince = 9 valeurs [x, y, z, dx, dy, dz, ux, uy, uz], reçu {len(v)}")
    return v


class VisuPince:
    def __init__(self, url="http://127.0.0.1:8765", timeout=0.5):
        self.url, self.timeout, self._prevenu = url.rstrip("/"), timeout, False

    def _post(self, msg):
        req = urllib.request.Request(self.url + "/api/pred", data=json.dumps(msg).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except OSError as e:
            if not self._prevenu:
                print(f"[visu] serveur injoignable ({e}). Lance `py serveur.py` dans ml_pince/visu. Le training continue.")
                self._prevenu = True
            return None

    def envoyer(self, pinces, info=""):
        """pinces : dict {id_prise: [x, y, z, dx, dy, dz, ux, uy, uz]}."""
        return self._post({"pinces": {str(k): _liste6(v) for k, v in pinces.items()}, "info": str(info)})

    def envoyer_lot(self, ids, preds, info=""):
        """ids : N identifiants ; preds : tableau (N, 9)."""
        if hasattr(preds, "detach"):
            preds = preds.detach().cpu()
        if hasattr(preds, "tolist"):
            preds = preds.tolist()
        return self.envoyer(dict(zip(ids, preds)), info)

    def poser(self, data=None, pred=None, info=""):
        """Pinces libres (hors dataset)."""
        return self._post({"libre_pince": {"data": _liste6(data), "pred": _liste6(pred)}, "info": str(info)})

    def effacer(self):
        return self._post({"effacer": True})
