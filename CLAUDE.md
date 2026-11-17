# Projet bras robotique SO-101 + caméra OV7670 (Côme Faÿ-Gomord)

Fichier de contexte pour Claude Code. Il résume tout ce qui a été fait dans les conversations
claude.ai jusqu'au 12 nov. 2026. Les détails sont dans `docs/`.

## Qui / comment travailler avec moi
- Côme, étudiant en BSc Mathematical Physics à Nottingham, autodidacte en programmation (Python d'abord, C/C++ ensuite).
  C'est mon premier projet physique et électronique.
- Réponds en **français informel**, **COURT**, droit au but. Écris les maths en LaTeX.
  Donne les termes techniques en anglais (je connais mieux les termes anglais que les français).
- Pour le code :
  - indique la bibliothèque d'origine de chaque fonction (ex. `pyserial`, `numpy`) ;
  - indique les entrées (inputs) et l'objet sur lequel la fonction agit ;
  - explique les maths derrière.
- Je veux comprendre le bas niveau (protocole, câblage, résistances), pas une solution clé en main opaque.
- Si tu n'es pas sûr à 100 %, dis-le plutôt que d'inventer.
- Fichiers renvoyés après modification : **change toujours le nom** (suffixe `_v2_<changement>`), jamais le même nom.
- Quand je galère sur une notion : fais un schéma.
- Mails : jamais de tiret long, utilise une virgule à la place.
- Ne suppose jamais qu'une étape a été faite si je ne l'ai pas confirmé.

## Objectif du projet
Bras 6 DDL (degrés de liberté, *DOF*) piloté depuis le PC Windows, à terme **depuis Claude Code** via une interface Python que je développe :
1. Manipulation et calibration des servos : **fait** (enregistrement/rejeu de gestes, calibration des limites).
2. Caméra OV7670 sur la pince, retour vidéo sur le PC : **en pause**, câblage non fonctionnel (voir plus bas).
3. Cinématique inverse (*inverse kinematics*, IK) à partir de l'URDF (`simulation/`).
4. Un peu de machine learning : détecter un objet précis et aller le toucher. La saisie viendra plus tard.
   Piste à terme : apprentissage par imitation (*imitation learning*), par exemple LeRobot.

## Matériel
| Élément | Détail |
|---|---|
| Structure | SO-101 *follower* (repo TheRobotStudio/SO-ARM100, Apache-2.0), imprimé en PLA au RP lab de Nottingham (contact Mark Hardy) |
| Servos | 6 × Waveshare **ST3215 12 V**, équivalent Feetech **STS3215** : 4096 pas/tour, centre 2048, 1 Mbps ; couple de blocage 30 kg·cm, courant de blocage 2,7 A |
| Carte servos | **Waveshare Bus Servo Adapter (A)**, USB, puce CH343, port **COM9** sur le PC ; jumper sur **B** (USB) |
| Alimentation | 12 V par le **jack DC 5,5 × 2,1** (pas le bornier, dont le MOSFET chauffe) ; 10 A conseillés (5 A trop juste) |
| Caméra | OV7670 18 broches **sans FIFO** ; étiquettes : 3.3V, DGND, SCL, SDA, VS, HS, PLK, XLK, D7–D0, RET, PWDN |
| Microcontrôleur caméra | **Waveshare RP2350-Plus** (même brochage que la Pico 2), firmware en C avec le Pico SDK 2.1 (pas de MicroPython) |
| Divers | breadboard, résistances 4,7 kΩ (pull-ups) et 47 Ω (série optionnelle), fils Dupont |

État au 10 nov. 2026 : bras assemblé et fonctionnel. Il a rejoué un geste appris en boucle pendant 15 min sans souci.
Charge max ≈ 300 g en bout de bras tendu ; à 500 g, il galère.

## Servos : IDs et articulations
Je suppose ici la convention LeRobot, que je n'ai pas vérifiée sur ton bras :

| ID | Joint (URDF) | Articulation |
|---|---|---|
| 1 | `shoulder_pan` | base (rotation) |
| 2 | `shoulder_lift` | épaule |
| 3 | `elbow_flex` | coude |
| 4 | `wrist_flex` | poignet (flexion) |
| 5 | `wrist_roll` | poignet (rotation) |
| 6 | `gripper` | pince |

Le protocole complet et la table de contrôle sont dans `docs/protocole_sts3215.md`.

## Arborescence (mise à jour le 14 nov. 2026)
Le détail de chaque fichier et de chaque fonction est dans **`LISEZMOI.md`** (racine du projet).
```
dataset/                        données originales de la collecte (jamais modifiées), origine.json
dataset_ml/                     dataset d'entraînement : 100 prises, manifeste.csv (images, cible, split 80/20)
ml_pince/                       tout le ML ; porte d'entrée : pipeline.py (une fonction par étape)
  modele_bras.py                modèle 3D (URDF + STL imprimés), milieux, cinématique directe, cible
  donnees.py, evaluation.py, suivi.py   modules à importer dans le training
  pretraitement.py (+ .json, cadre_inference.json)   image brute -> image comme dataset_ml
  visu/                         visualiseur du training (navigateur, 127.0.0.1:8765)
  station/                      station d'inférence : fenêtre + API 127.0.0.1:8770 + StationClient
ik/                             cinématique inverse + saisie : cible -> servos (moindres carrés dans les butées),
                                collision table, trajectoire (approche, descente en ligne droite), serrage par la charge ;
                                explications maths + code : ik/cinematique_inverse_explications.pdf
collecte/                       logiciel de collecte (app.py) : origine, calibration, prises
bras/                           calibration_bras.json (calibration réelle), aller_au_milieu.py, webcam*.py
simulation/                     URDF + MJCF officiels du SO-101 (so101_new_calib.urdf utilisé)
SO101_Follower_Arm_Parts/       STL imprimés (utilisés par le modèle 3D)
docs/                           protocole STS3215, historique et décisions

HORS du projet, dans Robo/annexes/ (non utilisé par le ML) :
  camera/                       caméra OV7670 (EN PAUSE) : firmware C, pc/camera.py, pc/diag.py, *.uf2, camera_ov7670.md
  cao/                          pièces à imprimer, supports caméra (STL + STEP, CadQuery)
  rp2350_autonome/              bras piloté par la RP2350
```

## Calibration et convention d'angle
- La calibration se fait dans la **collecte** (ou la station) : chaque servo à ses 2 butées, puis
  $\text{offset}_{new} = \text{offset}_{old} + (m - 2048)$ avec $m = (\min+\max)/2$, et limites $2048 \pm \text{plage}/2$ (EEPROM).
  Résultat dans `bras/calibration_bras.json`, avec l'historique des versions. **2048 = milieu entre mes butées.**
- Angle du modèle 3D : $q = (\text{pas} - 2048)\cdot\frac{2\pi}{4096} + \text{milieu}$. Le milieu est tiré des butées du modèle 3D (`ml_pince/analyse_butees.py`). Signes +1, vérifiés.
- Supprimés le 14 nov. : `setup_servos.py`, `apprendre_rejouer.py`, `calibrer_bras.py`, `cinematique.py` et les vieux scripts de `bras/`.

## Caméra : état (EN PAUSE)
Câblage prévu (RP2350-Plus) :

| Signal | Broche RP2350 |
|---|---|
| D0–D7 | GP0–GP7 |
| PLK (PCLK) | GP8 |
| HS (HREF) | GP9 |
| VS (VSYNC) | GP10 |
| XLK | GP11 (PWM 12,5 MHz) |
| SDA / SCL | GP12 / GP13 (I2C0 = SCCB), pull-ups 4,7 kΩ vers 3,3 V |

- Alimentation : 3.3V et RET au rail +, DGND et PWDN au rail −. Rail + relié à **3V3(OUT) (broche 36)** par le fil gris, rail − à **GND (broche 38)** par le fil marron.
- Symptômes :
  - `CAMERA NON DETECTEE` puis `ERR pas de signal`.
  - Le diagnostic v3 donne SDA/SCL à 0 V et aucun front sur PCLK/HREF/VSYNC.
  - Le rail + a été mesuré une fois à 1,05 V, puis la mesure suivante disait « GP26 relié à rien ».
  - Je suspecte que le rail + n'est pas à 3,3 V : alimentation non reliée, gris/marron inversés ou mauvais contact.
- Prochain test : relier GP26 (broche 31) directement au 3V3, relancer `diag.py`, mesurer le rail au multimètre.
  Il faut aussi vérifier la sérigraphie sous la carte.
- Détails : `../annexes/camera/camera_ov7670.md`.

## Pièces imprimées
- Support caméra retenu : **variante D**, un socle plat de 2 mm à **coller** (cyanoacrylate gel ou époxy) sur le dessus de la mâchoire mobile.
  La caméra suit l'ouverture de la pince, sans collision jusqu'à 90°.
- Mon nom « Côme Faÿ-Gomord » est en relief de 0,4 mm sur l'Upper_arm.
- Filament : Bambu Lab PLA Tough+ ; besoin estimé ≈ 400–460 g.

## Pistes pour la suite
1. Écrire le réseau (Côme le fait lui-même) : 2 images → `[x, y, z, dx, dy, dz, ux, uy, uz]` (bout du servo 5, direction des doigts d, direction mâchoire fixe → mobile u qui porte le roll ; décodage Gram-Schmidt).
2. Tester la station d'inférence sur le vrai bras : origine, alignement du cadre, détection du filigrane.
3. Tester la saisie (`ik/`, `st.saisir(pince)`) sur le vrai bras : faite et validée seulement en simulation.
4. Reprendre la caméra OV7670.
