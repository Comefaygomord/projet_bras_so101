"""
evaluation.py : pipeline ÉVALUATION (mêmes formules que modele_bras.ecarts et que la page de visu).

    from evaluation import erreurs, resume
    e = erreurs(Y_vrai, Y_pred)        # dict : position_mm, direction_deg, rotation_deg (N,) chacun
    print(resume(e))                    # moyenne / médiane / p90 / max

Maths, pour chaque prise :
  position  : ‖p̂ − p‖₂                          (mm, distance euclidienne)
  direction : arccos( d̂·d / (‖d̂‖ ‖d‖) )         (degrés, angle entre les 2 vecteurs)
  rotation  : angle entre û et u, projetés dans le plan ⟂ d   (degrés : erreur de rotation des mâchoires autour de d,
              c'est-à-dire l'erreur sur le poignet roll ; modele_bras.angle_rotation)
Bibliothèque : numpy.
"""
import numpy as np

from modele_bras import angle_rotation


def erreurs(Y_vrai, Y_pred):
    """Y (N, 9) en mm + d + u (ou (N, 6) : pas de rotation). Renvoie les erreurs par prise."""
    a, b = np.asarray(Y_vrai, float), np.asarray(Y_pred, float)
    da = a[:, 3:6] / np.linalg.norm(a[:, 3:6], axis=1, keepdims=True)
    db = b[:, 3:6] / (np.linalg.norm(b[:, 3:6], axis=1, keepdims=True) + 1e-12)
    e = {"position_mm": np.linalg.norm(b[:, :3] - a[:, :3], axis=1),
         "direction_deg": np.degrees(np.arccos(np.clip((da * db).sum(1), -1, 1)))}
    if a.shape[1] >= 9 and b.shape[1] >= 9:
        e["rotation_deg"] = angle_rotation(da, a[:, 6:9], b[:, 6:9])
    return e


def resume(e):
    """Statistiques lisibles d'un dict renvoyé par erreurs()."""
    out = {}
    for k, v in e.items():
        out[k] = {"moyenne": float(v.mean()), "mediane": float(np.median(v)),
                  "p90": float(np.percentile(v, 90)), "max": float(v.max())}
    return out


def texte(e):
    r = resume(e)
    return (f"position {r['position_mm']['moyenne']:.1f} mm (méd. {r['position_mm']['mediane']:.1f}) · "
            f"direction {r['direction_deg']['moyenne']:.1f}° (méd. {r['direction_deg']['mediane']:.1f})"
            + (f" · rotation {r['rotation_deg']['moyenne']:.1f}° (méd. {r['rotation_deg']['mediane']:.1f})"
               if "rotation_deg" in r else ""))
