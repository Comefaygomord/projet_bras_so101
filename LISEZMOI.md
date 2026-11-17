# projet_bras_so101 : guide complet

**But du ML** : à partir des 2 photos (dessus + côté) prises **bras à l'origine**, prédire où doit aller la pince :
**`[x, y, z, dx, dy, dz, ux, uy, uz]`** (9 sorties).
- x, y, z : bout du servo 5, c'est-à-dire l'origine de la pièce de pince, en mm, dans le repère de la base (z vers le haut, +x devant) ;
- dx, dy, dz : direction des doigts, vecteur unitaire ;
- ux, uy, uz : direction de la mâchoire fixe vers la mâchoire mobile, unitaire et perpendiculaire à d. Elle donne la rotation des mâchoires autour de d, donc le **poignet roll**.
  Deux vecteurs plutôt qu'un angle : un angle saute de +180° à −180°, les vecteurs varient sans à-coup (représentation « 6D » de l'orientation).

Le réseau, c'est toi qui le fais, dans ta propre arborescence. Tout le reste s'appelle **depuis Python**, sans
ligne de commande : données, évaluation, suivi, visualisation, inférence sur le vrai bras.

Sommaire :
1. Arborescence
2. Démarrage rapide depuis ton fichier
3. Référence, fichier par fichier
4. Fichiers de données
5. À savoir

---

## 1. Arborescence
```
projet_bras_so101/
├── LISEZMOI.md                     ce guide
├── CLAUDE.md                       contexte du projet pour Claude Code
│
├── dataset/                        DONNÉES ORIGINALES de la collecte (jamais modifiées)
│   ├── origine.json                pose d'origine des 6 servos (définie dans la collecte)
│   ├── index.csv, meta.json
│   └── session_<date>/prise_xxxx/  dessus.png, cote.png (640×480), prise.json
│
├── dataset_ml/                     DATASET D'ENTRAÎNEMENT (100 prises)
│   ├── manifeste.csv               1 ligne = 1 prise : id, split, images, cible, pas
│   ├── manifeste_meta.json         milieux et programme utilisés pour les cibles
│   ├── augmentation.json           contient le split train/val (prises_val)
│   ├── recadrage.json, fusion.json, meta.json, origine.json   traçabilité de la création
│   ├── refs/filigrane_W1_masque.png, filigrane_W2_masque.png  masques des filigranes DroidCam
│   └── prise_xxxx/                 dessus.png (240×169), cote.png (491×206), prise.json (+ clé "pince")
│
├── ml_pince/                       TOUT LE ML
│   ├── pipeline.py                 porte d'entrée : une fonction par étape
│   ├── modele_bras.py              modèle 3D du bras + calcul de la cible (seule source)
│   ├── donnees.py                  manifeste -> tableaux numpy ; Normaliseur ; vérification du dataset
│   ├── evaluation.py               erreurs de position (mm), direction et rotation (°)
│   ├── suivi.py                    lien training ↔ visu ↔ fichiers de résultats (runs/)
│   ├── pretraitement.py            image brute 640×480 -> image comme dataset_ml (inférence)
│   ├── pretraitement.json          paramètres FIXES du prétraitement (ne pas modifier)
│   ├── cadre_inference.json        cadre + filigrane à ajouter (modifié par la station)
│   ├── construire_manifeste.py     recalcule les cibles du dataset
│   ├── analyse_butees.py           butées mécaniques du modèle 3D (d'où viennent les milieux)
│   ├── butees_modele.json          résultat de l'analyse des butées
│   ├── runs/                       créé par Suivi : un dossier par essai
│   ├── visu/                       visualiseur du TRAINING (navigateur)
│   │   ├── serveur.py              serveur local 127.0.0.1:8765
│   │   ├── page.html               page 3D (three.js) : pince data vs pince prédite
│   │   ├── client_visu.py          VisuPince : envoie les prédictions au serveur
│   │   ├── faux_training.py        fausses prédictions pour tester
│   │   └── vendor/                 three.js (hors ligne)
│   └── station/                    STATION D'INFÉRENCE (vrai bras + caméras)
│       ├── station.py              cœur sans fenêtre : bras, caméras, prétraitement, calibration
│       ├── app_station.py          fenêtre : vue en direct, cadre, boutons du bras
│       ├── api_station.py          serveur local 127.0.0.1:8770 (pour ton code)
│       ├── client_station.py       StationClient + demarrer_station() : à importer dans ton code
│       ├── simulation_modele.py    simulateur calé sur les butées du modèle 3D
│       └── tests/test_station_sim.py   test complet en simulation
│
├── ik/                             CINÉMATIQUE INVERSE + SAISIE (calcul pur, sans matériel)
│   ├── cinematique_inverse.py      cible -> positions des servos (moindres carrés dans les butées)
│   ├── collisions.py               le bras (pince ouverte) touche-t-il la table ?
│   ├── trajectoire.py              plan de saisie : approche, descente en ligne droite, remontée, retour
│   ├── cinematique_inverse_explications.pdf   explication détaillée (maths + code), 16 pages
│   ├── doc/                        source du PDF : cinematique_inverse.tex + construire_pdf.py (régénère tout)
│   └── tests/test_saisie_sim.py    saisie complète en simulation (objet simulé dans la pince)
│
├── collecte/                       LOGICIEL DE COLLECTE (origine, calibration, prises)
│   ├── app.py                      fenêtre de collecte
│   ├── bus.py                      seul thread qui parle au port série (COM9)
│   ├── feetech.py                  protocole des servos STS3215
│   ├── cameras.py                  un thread par caméra
│   ├── calibration.py              maths + fichier de calibration
│   ├── dataset.py                  écriture des prises
│   ├── simulation.py               faux servos / fausses caméras pour les tests de la collecte
│   ├── verifier_prises.py          revoir les prises
│   ├── config.json                 port COM, caméras, vitesses, chemins
│   └── tests/test_app_sim.py
│
├── bras/
│   ├── calibration_bras.json       CALIBRATION RÉELLE (offsets + limites), écrite par la collecte / la station
│   ├── aller_au_milieu.py          tous les servos à 2048
│   ├── webcam.py, webcam_direct.py, webcam_partage.py   captures webcam pour Claude
│   └── captures/
│
├── simulation/                     URDF / MuJoCo officiels du SO-101 (so101_new_calib.urdf utilisé)
├── SO101_Follower_Arm_Parts/       tes STL imprimés (utilisés par le modèle 3D)
└── docs/                           protocole STS3215, historique

Robo/annexes/                       HORS du projet (non utilisé par le ML)
├── camera/                         caméra OV7670 en pause : firmware RP2350, scripts PC, camera_ov7670.md
├── cao/                            pièces à imprimer, supports caméra (STL + STEP)
└── rp2350_autonome/                bras piloté par la RP2350
```

---

## 2. Démarrage rapide depuis ton fichier
### Une seule ligne de chemin
```python
import sys
sys.path.insert(0, r"C:\Users\faygo\Projects\Robo\projet_bras_so101\ml_pince")
import pipeline            # ajoute aussi visu/ et station/ au chemin
```

### Entraîner
```python
from donnees import charger, Normaliseur, canaux_en_premier
from suivi import Suivi

pipeline.verifier()                                         # dataset OK ?
tr = charger("train", taille_dessus=(60, 42), taille_cote=(123, 52))   # tailles : ton choix
va = charger("val",   taille_dessus=(60, 42), taille_cote=(123, 52))
norm = Normaliseur.ajuster(tr["Y"])                          # sur le TRAIN seulement
Ytr = norm.encoder(tr["Y"])
suivi = Suivi("essai1", normaliseur=norm)                    # ouvre la visu dans le navigateur
for epoch in range(N):
    ...                                                      # TON réseau : tr["dessus"], tr["cote"] -> Ytr
    pred_mm = norm.decoder(sortie_val)
    suivi.fin_epoch(epoch, va["ids"], va["Y"], pred_mm, perte=loss)
suivi.fin()
```

### Inférence sur le vrai bras
```python
from donnees import Normaliseur
norm = Normaliseur.charger(r"...\ml_pince\runs\essai1\normalisation.json")
st = pipeline.station()                                      # ouvre la fenêtre (sim=True : sans matériel)
st.origine()                                                 # même pose que sur les photos d'entraînement
x = st.image(taille_dessus=(60, 42), taille_cote=(123, 52))  # MÊMES tailles qu'au training
entree_d, entree_c = x["dessus"][None], x["cote"][None]      # (1, H, W, 3) : une image = un batch de 1
pred = norm.decoder(ton_reseau(entree_d, entree_c))          # (1, 9) : [x, y, z, dx, dy, dz, ux, uy, uz]
st.fermer()                                                  # ferme la fenêtre (le couple reste tel quel)
```

---

## 3. Référence, fichier par fichier
Notation : `fonction(arguments) -> ce qui est renvoyé`. « Porte » = la ligne d'import à mettre dans ton fichier.

### ml_pince/pipeline.py : porte d'entrée
**Porte** : `import pipeline`. Chaque fonction appelle le module concerné ; la ligne de commande est optionnelle (`py pipeline.py <commande>`).

| fonction | rôle | renvoie | durée |
|---|---|---|---|
| `verifier(verbeux=True)` | contrôle `dataset_ml` : images présentes, tailles, split, cibles = recalcul depuis les pas, milieux à jour | `{ok, problemes, n_train, n_val, tailles}` | ~1 s |
| `cibles(verbeux=True)` | recalcule les cibles (à faire si un milieu change dans `modele_bras.py`) | `{n_prises, n_train, n_val, manifeste}` | ~1 s |
| `butees(ecrire=True, verbeux=True)` | ré-analyse les butées du modèle 3D | `{joint: {q_min_deg, q_max_deg, milieu_deg, ...}}` | ~25 s |
| `pretraitement(verbeux=True)` | refait `dataset_ml` depuis `dataset/` et compare pixel par pixel | `True` si 100/100 identiques | ~10 s |
| `visu(navigateur=True, port=8765)` | ouvre le visualiseur dans un thread de TON programme (non bloquant) | serveur, ou `None` s'il tournait déjà | immédiat |
| `faux_training(epochs=10, pause_s=2.0)` | envoie de fausses prédictions à la visu | erreur moyenne par époque (mm) | epochs × pause |
| `station(sim=False, port=8770)` | ouvre la fenêtre de la station (autre processus) | `StationClient` connecté | ~5 s |
| `tester_station(verbeux=True)` | test complet de la station en simulation | `True` si tout est OK | ~30 s |
| `collecte(sim=False)` | ouvre le logiciel de collecte (autre processus) | `subprocess.Popen` | immédiat |
| `planifier(pince)` | plan de saisie sans matériel : IK, butées, table, trajectoire depuis l'origine | plan (voir § ik) | ~1 s |
| `tester_saisie()` | saisie complète en simulation | `True` si tout est OK | ~60 s |

### ml_pince/modele_bras.py : le modèle du bras (seule source de calcul)
**Porte** : `from modele_bras import CIBLE, pince_depuis_pas, fk_batch, orthonormer, ecarts`

| nom | rôle |
|---|---|
| `CIBLE` | `["x_mm","y_mm","z_mm","dx","dy","dz","ux","uy","uz"]` : ordre des 9 sorties |
| `JOINTS` | noms des servos 1..6 (`shoulder_pan` … `gripper`) |
| `MILIEU_DEG` | milieu de chaque articulation entre les butées du modèle 3D |
| `DATASET`, `URDF`, `PIECES` | chemins de `dataset_ml`, de l'URDF, de tes STL |
| `pas_vers_q(pas) -> rad` | $q = (\text{pas}-2048)\cdot 2\pi/4096 + \text{milieu}$, pour un tableau (…, 6) |
| `fk_batch(pas) -> (N,4,4)` | cinématique directe : repère de la pince dans le repère de la base (m). $T = \prod_{i=1}^{5} T_{\text{origin},i}\,R(\hat a_i, q_i)$ |
| `pince_depuis_pas(pas) -> (N,9)` | la cible : $p = T_{[:3,3]}$ en mm, $d = -T_{[:3,2]}$, $u = T_{[:3,0]}$ |
| `orthonormer(d, u)` | Gram-Schmidt : $d/\lVert d\rVert$, puis $u$ moins sa composante le long de $d$, normalisé |
| `repere_pince(pince) -> 4×4` | repère d'affichage d'une pince à partir de [p, d, u] |
| `ecarts(vraie, pred) -> (mm, °, °)` | erreur de position, de direction et de rotation des mâchoires sur une prise |
| `lire_urdf() -> dict` | description de la scène 3D (utilisée par les pages web) |

### ml_pince/donnees.py : données
**Porte** : `from donnees import charger, Normaliseur, canaux_en_premier`

| fonction | rôle / sortie |
|---|---|
| `charger(split=None, taille_dessus=None, taille_cote=None)` | `"train"`, `"val"` ou `None` (tout) → dict : `ids` (liste), `dessus` (N,H,W,3), `cote` (N,H,W,3), `Y` (N,9), `pas` (N,6). Images RGB float32 dans [0, 1]. Une taille (largeur, hauteur) donnée les redimensionne avec Pillow (bilinéaire). |
| `charger_image(chemin, taille=None)` | 1 PNG → float32 RGB [0, 1] (H,W,3) |
| `lire_manifeste(split=None)` | lignes brutes de `manifeste.csv` (dicts) |
| `canaux_en_premier(X)` | (N,H,W,C) → (N,C,H,W), le format PyTorch |
| `verifier_dataset(verbeux=True)` | même chose que `pipeline.verifier()` |
| `Normaliseur.ajuster(Y_train)` | position : $\tilde x = (x-\mu)/\sigma$ par axe (statistiques du train) ; d et u inchangés |
| `norm.encoder(Y)` / `norm.decoder(Yn)` | aller / retour ; `decoder` rend d unitaire et u unitaire et ⟂ d (Gram-Schmidt) |
| `norm.sauver(chemin)` / `Normaliseur.charger(chemin)` | à garder avec ton modèle : sans lui, impossible de décoder |

### ml_pince/evaluation.py : erreurs
**Porte** : `from evaluation import erreurs, resume, texte`

| fonction | sortie |
|---|---|
| `erreurs(Y_vrai, Y_pred)` | `{position_mm, direction_deg, rotation_deg}` (N,) chacun : $\lVert\hat p - p\rVert$, $\arccos(\hat d\cdot d)$, angle entre $\hat u$ et $u$ projetés dans le plan ⟂ d |
| `resume(e)` | moyenne, médiane, p90, max de chaque erreur |
| `texte(e)` | une ligne lisible |

### ml_pince/suivi.py : lien training ↔ visu ↔ fichiers
**Porte** : `from suivi import Suivi`

| méthode | rôle |
|---|---|
| `Suivi(nom, normaliseur=None, visu=True, ouvrir_visu=True, config=None)` | crée `runs/<nom>/` (config.json, normalisation.json, historique.csv). Si aucune visu ne tourne, en ouvre une ; puis il la vide. `config` = dict libre (hyperparamètres…). |
| `.fin_epoch(epoch, ids, Y_vrai_mm, Y_pred_mm, perte=None)` | calcule les erreurs, affiche une ligne, complète `historique.csv`, envoie à la visu, et écrit `meilleures_predictions.csv` si l'erreur s'améliore. Renvoie le résumé. |
| `.fin()` | affiche la meilleure erreur |

### ml_pince/pretraitement.py : image brute → image du dataset
**Porte** : `from pretraitement import Pretraitement`. La station l'appelle pour toi ; tu peux l'utiliser seul sur des images enregistrées.

| méthode | rôle |
|---|---|
| `Pretraitement()` | lit `pretraitement.json` (fixe) et `cadre_inference.json` (cadre, filigrane) |
| `pre.appliquer(dessus_bgr, cote_bgr) -> (d, c)` | brutes 640×480 BGR → 240×169 et 491×206 BGR uint8, comme les PNG de `dataset_ml` |
| `pre.dessus(img, cadre=None, filigrane=None)`, `pre.cote(img, cadre=None)` | une seule image ; `cadre=(x, y)` et `filigrane` remplacent le réglage du fichier |
| `Pretraitement.vers_modele(img_bgr, taille=None)` | BGR uint8 → RGB float32 [0, 1], **exactement** comme `donnees.charger` |
| `pre.detecter_filigranes(img)` | filigranes DroidCam présents dans l'image brute (`["W2"]`…) |
| `pre.definir_cadre(cam, x, y)` / `pre.cadre` | déplacer / lire le cadre (taille fixe, borné à l'image) |
| `verifier_reproduction()` | même chose que `pipeline.pretraitement()` |

**Dessus**, dans l'ordre :
1. détection du vrai filigrane (texte plus clair que son fond : contraste > 25), qui est **gardé** ;
2. recadrage ;
3. aller-retour sRGB → linéaire → sRGB, identique à la création du dataset ;
4. ajout du filigrane de synthèse **manquant**, $I' = I(1-a) + 255a$ avec $a$ = opacité × masque flouté, pour que l'image ait les deux filigranes comme à l'entraînement.

**Côté** : seulement le recadrage (2) et l'aller-retour sRGB (3).

**Vérifié** : en mode dataset, 100/100 prises identiques ; en mode inférence, 2 % des pixels du dessus diffèrent (le texte du vrai filigrane) ; image de côté identique.

### ml_pince/construire_manifeste.py et analyse_butees.py
| porte | rôle |
|---|---|
| `from construire_manifeste import construire` ; `construire()` | réécrit `manifeste.csv`, `manifeste_meta.json` et la clé `pince` des `prise.json`. Déterministe. |
| `from analyse_butees import analyser` ; `analyser(ecrire=True)` | butées mécaniques du modèle 3D. Les pièces fixes sont découpées en voxels de 1 mm ; on fait tourner la pièce mobile par pas de 0,5° jusqu'à pénétration. Résultat dans `butees_modele.json`. |

### ml_pince/visu/ : visualiseur du training
| fichier | porte | rôle |
|---|---|---|
| `serveur.py` | `from serveur import demarrer` ; `srv = demarrer(port=8765, navigateur=True)` | serveur dans un thread, non bloquant ; `srv.shutdown()` l'arrête. Plus simple : `pipeline.visu()` ou `Suivi(...)`. |
| `client_visu.py` | `from client_visu import VisuPince` | `VisuPince().envoyer_lot(ids, pred_mm, info="...")`, `.envoyer({id: [6]})`, `.poser(data=[6], pred=[6])`, `.effacer()`. Inutile si tu utilises `Suivi`. |
| `faux_training.py` | `from faux_training import faux_training` | test de la visu |
| `page.html` | — | page 3D : pince data (bleue) vs prédite (orange), bras data transparent, erreurs |

### ml_pince/station/ : inférence sur le vrai bras
**Porte** : `st = pipeline.station()`, ou `from client_station import demarrer_station, StationClient`.

La fenêtre (`app_station.py`) et ton code appellent **les mêmes fonctions**. Une caméra ou le port COM ne s'ouvrent que dans un programme à la fois : la fenêtre possède le matériel, et ton code lui parle par l'API locale (127.0.0.1:8770).

| méthode de `st` (= bouton de la fenêtre) | rôle / sortie |
|---|---|
| `image(taille_dessus=None, taille_cote=None, format="modele")` | les 2 images prétraitées comme `dataset_ml`. `"modele"` : RGB float32 [0, 1] ; `"bgr"` : uint8 comme les PNG. Contient aussi `filigrane_detecte`, `cadre`, `ecart_ms`. |
| `images_brutes()` | 640×480 BGR non traitées, prises au même instant |
| `capturer(dossier=None)` | enregistre brut + prétraité + pose dans `station/captures/<date>/` ; renvoie le dossier |
| `cadre()`, `deplacer_cadre(cam, x, y)`, `cadre_session()` | lire / déplacer (`cam` = `"dessus"` ou `"cote"`) / remettre le cadre de la dernière session d'entraînement |
| `filigrane(mode=None)` | filigrane de synthèse à ajouter : `"auto"` (celui qui manque), `"W1"`, `"W2"`, `"les deux"`, `"aucun"` |
| `pose()`, `pose_origine()` | positions actuelles (pas) / pose d'origine de la collecte (`dataset/origine.json`) |
| `aller(pose, attendre=True, timeout=30)` | déplacement lent vers `[6 pas]` ou `{id: pas}` ; avec `attendre`, rend la main une fois arrivé (`arrive`) |
| `origine(attendre=True)` | va à l'origine de la collecte |
| `tenir()`, `relacher(servos=None)` | couple ON / OFF (le bras tombe) |
| `calibration_debut(servos="tous")` | coupe le couple des servos choisis (`5`, `[5, 6]`…) et suit leurs min/max ; amène-les à leurs 2 butées |
| `calibration_suivi()` | `{id: pos, min, max, plage_deg, plage_avant_deg}` |
| `calibration_fin(ecrire=False)` | offset et limites (2048 = milieu entre tes butées) + alertes. `ecrire=True` les écrit en EEPROM et dans `bras/calibration_bras.json`. |
| `arret_urgence()` | couple coupé partout |
| `etat()` | servos, caméras, calibration, cadre, filigrane |
| `fermer()` | ferme la fenêtre ouverte par `pipeline.station()` / `demarrer_station()` |

| fichier | rôle |
|---|---|
| `station.py` | classe `Station` : les mêmes méthodes, en direct sur le matériel, sans fenêtre (`Station().demarrer()` … `.arreter()`). Elle réutilise `collecte/bus.py`, `cameras.py` et `calibration.py`. |
| `app_station.py` | la fenêtre. `lancer(sim=False)` l'ouvre dans ce processus et bloque jusqu'à sa fermeture. |
| `api_station.py` | `lancer_api(station, port)` : le serveur local. Images en PNG base64, seules les méthodes listées sont accessibles. |
| `client_station.py` | `demarrer_station(sim=False)` (ouvre la fenêtre si besoin) et `StationClient` (mêmes méthodes, par HTTP) |
| `simulation_modele.py` | en simulation, les servos prennent les butées du modèle 3D : $\text{pas} = 2048 + (q_{\text{butée}} - \text{milieu})\cdot 4096/360$. La vraie origine est donc atteignable. |
| `tests/test_station_sim.py` | test complet (appelé par `pipeline.tester_station()`) |

**Dans la fenêtre** :
- **en haut**, la vue en direct avec le cadre vert, qui se glisse à la souris ou aux flèches (1 px, 10 px avec Maj), sans zoom ni changement de taille ;
- **dessous**, l'image prétraitée, avec « Superposer le dataset » (50 %) pour aligner le cadre bras à l'origine ;
- **en bas**, le choix du filigrane à ajouter, la capture, et pour le bras : Origine, Tenir, Relâcher, Recalibrer…, ARRÊT D'URGENCE (Échap).

### ik/ : cinématique inverse et saisie
**Porte** :
- sur le bras : `st = pipeline.station()`, puis `st.saisir(pince)` ;
- sans matériel : `pipeline.planifier(pince)`.

Explication détaillée (maths + code) : `ik/cinematique_inverse_explications.pdf` (régénérable avec `py ik/doc/construire_pdf.py`).

**`st.saisir(pince, seuil_charge_pct=30, attente_s=3, relacher_a_la_fin=True, ouverture_deg=60, marge_table_mm=3, executer=True)`**
1. **Planifie**, sans bouger : IK de la cible, butées, table pince ouverte, chemin complet. Si ce n'est pas atteignable, le bras ne bouge pas et le rapport donne la raison.
2. **Ouvre** la pince de 60° depuis sa butée fermée.
3. **Approche** : mouvement articulaire doux (*minimum jerk*) jusqu'à 60 mm en arrière de la cible, le long de l'axe de la pince. Si c'est hors de portée, 40 puis 20 mm.
4. **Descend en ligne droite** jusqu'à la cible, la direction de la pince restant constante.
5. **Pince** : fermeture progressive jusqu'à ce que la charge atteigne `seuil_charge_pct` (ou que la pince bloque), puis serrage d'un cran fixe.
6. **Remonte** en ligne droite.
7. **Revient à l'origine** de la collecte.
8. **Attend** 3 s, puis **relâche tous les servos**. Le bras retombe sur ses butées et lâche l'objet.

`executer=False` renvoie seulement le plan.

| fonction | rôle |
|---|---|
| `st.planifier_saisie(pince, ouverture_deg=60, marge_table_mm=3, roll_libre=False)` | le plan, depuis la pose actuelle |
| `st.ouvrir_pince(ouverture_deg=60)` / `st.pincer(seuil_charge_pct=30)` | séparément |
| `st.limites()` | limites utilisées : ta calibration, resserrée de 20 pas (environ 1,8°) |
| `cinematique_inverse.ik(pince, limites=None, depart_pas=None, roll_pas=None)` | `{atteignable, raison, pas (6), erreur_position_mm, erreur_direction_deg, erreur_rotation_deg, pince_obtenue (9)}` |
| `cinematique_inverse.roll_pour_u(pas6, u, limites)` | roll (pas) qui tourne les mâchoires vers u : $\varphi = \operatorname{atan2}(u'\cdot y_0,\ u'\cdot x_0)$ |
| `collisions.verifier_table(pas6, marge_mm=5)` | `{ok, garde_mm, piece, z_min_mm}`, calculé sur tous les sommets des STL |
| `trajectoire.planifier_saisie(pince, depart_pas, origine_pas, limites)` | `{atteignable, raison, ik, segments: [{nom, type, poses, dt}], verifications, duree_s}` |

**Atteignable, ça veut dire quoi ?** Le problème se coupe en deux :
1. **p et d** : seuls 4 servos les changent (le roll tourne autour de d). 5 contraintes pour 4 servos : l'IK cherche les 4 angles **dans les butées** qui minimisent l'écart, en donnant la priorité à la position.
2. **u** : une fois les 4 premiers fixés, seul le roll le change. Formule directe : $\varphi = \operatorname{atan2}(u'\cdot y_0,\ u'\cdot x_0)$, roll $= r_0 + \varphi\cdot 4096/2\pi$. On garde la valeur qui est dans les limites du servo 5, qui ne fait pas un tour complet.

Une cible est atteignable si :
- l'écart de position est ≤ 3 mm ;
- l'écart de direction est ≤ 8° ;
- l'écart de rotation des mâchoires est ≤ 8° (sinon : u demandé dans la zone morte du roll) ;
- la pince ouverte reste au-dessus de la table **avec ce roll**. Sinon, le plan est refusé. `roll_libre=True` autorise un autre roll.

Une ancienne cible à 6 valeurs reste acceptée : le roll est alors celui de la pose de départ.

**Validation** :
- sur tes 100 prises, l'IK retrouve les vrais pas des 5 servos (roll compris) à environ 1 pas près ;
- 97 saisies sur 100 sont planifiables avec le vrai roll. Les 3 refusées sont des poses où le vrai bras se trouvait, mais que le modèle juge à moins de 3 mm de la table : c'est la marge prudente du modèle ;
- en simulation, la descente réelle reste à 0,3 mm de la ligne droite, et le serrage s'arrête sur l'objet.

**Serrer jusqu'à une résistance x : comment le servo réagit**
- Le STS3215 est **asservi en position** : son couple est à peu près $K_p\,(\text{consigne}-\text{position})$, plafonné.
- Contre un objet, la position s'arrête alors que la consigne continue : l'écart, le couple et la **charge** (registre 60, en %) augmentent.
- `pincer` descend la consigne pas à pas et s'arrête dès que la charge atteint x %, puis maintient un écart fixe de 12 pas. La force de serrage est donc constante, quelle que soit la largeur de l'objet.
- Plus le seuil et l'écart sont grands, plus le servo force, chauffe et consomme (jusqu'à 2,7 A en blocage).

### collecte/ : logiciel de collecte
**Porte** : `pipeline.collecte()`. Il définit l'origine (`dataset/origine.json`) et écrit la calibration (`bras/calibration_bras.json`) que tout le reste utilise. Ses modules `bus`, `feetech`, `cameras` et `calibration` sont réutilisés par la station. Détails : `collecte/LISEZMOI.md`.

### bras/
| fichier | rôle |
|---|---|
| `calibration_bras.json` | calibration réelle : offset et limites par servo, avec l'historique des versions |
| `aller_au_milieu.py` | interactif : `py aller_au_milieu.py COM9` met les 6 servos à 2048. Même chose depuis Python : `st.aller([2048] * 6)`. |
| `webcam.py`, `webcam_direct.py`, `webcam_partage.py` | captures webcam (pour que Claude voie le bras) |

---

## 4. Fichiers de données
| fichier | contenu | écrit par | lu par |
|---|---|---|---|
| `dataset_ml/manifeste.csv` | id, split, chemins des images, cible, session d'origine, version de calibration, pas | `pipeline.cibles()` | `donnees.charger`, visu |
| `dataset_ml/prise_xxxx/prise.json` | pose finale, télémétrie, origine, clé `pince` | collecte + `cibles()` | — |
| `ml_pince/pretraitement.json` | cadres des sessions, masques et opacités des filigranes (W1 0,546 ; W2 0,415), tailles | création du dataset | `Pretraitement` |
| `ml_pince/cadre_inference.json` | cadre d'inférence (x, y) par caméra, filigrane à ajouter | la station | `Pretraitement` |
| `ml_pince/butees_modele.json` | butées du modèle 3D par articulation | `pipeline.butees()` | simulateur de la station |
| `ml_pince/runs/<nom>/` | config.json, normalisation.json, historique.csv, meilleures_predictions.csv | `Suivi` | toi (inférence : normalisation.json) |
| `dataset/origine.json` | pose d'origine | collecte | station (`origine()`) |
| `bras/calibration_bras.json` | calibration réelle | collecte / station | collecte, station, `analyse_butees` |

---

## 5. À savoir
- **Mêmes conditions qu'à l'entraînement** : les photos sont prises **bras à l'origine**. Fais `st.origine()` avant `st.image()`, et donne à `st.image` **les mêmes tailles** qu'à `charger`.
- **Garde le Normaliseur** : `runs/<nom>/normalisation.json` va avec ton modèle.
- **Origine du servo 4** : 893, légèrement sous sa limite de calibration (906). Le vrai servo s'arrêtera probablement environ 13 pas avant, soit environ 1°.
- **Signes** des articulations : +1 partout. Vérifiés pour l'épaule, le coude et le poignet par la cohérence avec la table, et pour la base sur les photos.
- **Une seule appli à la fois** sur les caméras et le port COM : ferme la collecte avant la station, et inversement.
- **Station** testée en simulation uniquement, pas encore sur le vrai bras.
