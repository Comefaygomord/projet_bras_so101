# Collecte de démonstrations de saisie (SO-101 + 2 caméras)

## Lancer
```
pip install pyserial opencv-python numpy PySide6-Essentials
py app.py --sim          # tout simulé : pour découvrir l'interface sans le bras
py app.py                # vrai bras (COM9) + caméras de config.json
py app.py --lister       # liste les webcams Windows (index pour config.json)
py verifier_prises.py    # revoir les prises (photos + pose finale)
py tests/test_app_sim.py # test automatique complet, sans matériel
```

## Une prise
1. **Remettre à l'origine** : le bras va lentement (400 pas/s) à la pose d'origine, toujours la même,
   donc pas de biais d'une image à l'autre.
2. **PHOTO** : une image de chaque caméra, prises en même temps. Le bouton ne marche que si tout est OK
   (survole-le pour voir ce qui manque) :
   - bras calibré ;
   - bras tenu et à moins de 25 pas de l'origine sur chaque servo ;
   - les 2 caméras vivantes.

   Si une caméra ne répond pas, **rien** n'est gardé. **Au bout de 1 s, le couple est coupé : tiens le bras.**
3. Tu amènes la pince sur le bloc rouge et tu le saisis à la main.
4. **Enregistrer la pose** : médiane des positions sur 0,3 s. Le bras se bloque ensuite dans cette pose,
   donc tu peux le lâcher. Retour à l'étape 1.

- **Annuler la prise** : efface les photos de la prise en cours.
- **Supprimer la dernière prise** : la déplace dans `dataset/_corbeille/`, le compteur redescend.
- **Échap** ou le bouton rouge : arrêt d'urgence, couple coupé partout (un paquet broadcast).

## Première utilisation (le bras n'est PAS calibré)
1. **Recalibrer… ▸ tous** : chaque articulation à ses 2 butées, puis Valider. Ça écrit Homing_Offset + limites
   en EEPROM, après confirmation.
2. **Centrer** puis **Relâcher** : tu vérifies à l'œil que 2048 = milieu de chaque articulation.
3. Place le bras dans la pose de départ voulue (bien au-dessus de la table, pince ouverte, hors du champ
   si possible), puis **Définir l'origine**.

Servo 5 qui a glissé : choisis **servo 5** puis **Recalibrer…**. Seul lui est relâché, les autres restent tenus.
L'historique est dans `bras/calibration_bras.json` : date, ancien offset, plage. Tu peux donc
voir à quelle fréquence il glisse. Le logiciel ne fait **pas** confiance aux anciens `calibration_bras*.json`.

## Fichiers produits
```
dataset/
  meta.json  origine.json  index.csv        (index.csv = 1 ligne par prise : pas + degrés des 6 servos)
  session_2026-11-13_19h30/
    ref_dessus.png ref_cote.png             1re photo de la session, comparée à la session précédente
    prise_0001/ dessus.png cote.png prise.json
```
`prise.json` contient :
- pose finale (pas, °, rad, et de combien elle bougeait) ;
- télémétrie (vitesse, charge, courant, tension, température) ;
- pose au moment de la photo et origine utilisée ;
- version de calibration ;
- horodatages `time.perf_counter()` de chaque image et écart entre les 2 caméras.

Avec `--sim`, tout va dans `dataset_sim/` et `sim_calibration.json` : jamais mélangé avec le vrai.

## Connecter DroidCam (téléphone = vue du dessus)
Recommandé : **Wi-Fi, lecture directe par URL**. Rien à installer sur le PC, OpenCV lit le flux MJPEG.
1. Téléphone et PC sur **le même réseau Wi-Fi**. ⚠ **eduroam** bloque souvent la communication entre
   appareils : dans ce cas, fais un **partage de connexion** (*hotspot*) depuis le téléphone et connecte
   le PC dessus.
2. Ouvre l'appli DroidCam. Elle affiche **WiFi IP** (ex. `192.168.1.42`) et **DroidCam Port** (`4747`).
3. Test dans le navigateur du PC : `http://192.168.1.42:4747`. Tu dois voir la page DroidCam.
   Puis `http://192.168.1.42:4747/video` doit montrer le flux.
   (Je suis quasi sûr du chemin `/video`. Sinon, prends le lien du flux sur la page d'accueil.)
4. **Ferme l'onglet du navigateur** : DroidCam n'accepte qu'**un seul client** à la fois.
5. Dans `config.json` : `"camera_dessus": "http://192.168.1.42:4747/video"`.
6. Laisse l'appli au premier plan et l'écran allumé, branche le chargeur. Désactive l'économiseur de
   batterie pour DroidCam.

Si le Wi-Fi décroche :
- **USB, sans client Windows** : active le débogage USB (Options développeur) et installe *Android
  platform-tools* (`adb`). Lance `adb forward tcp:4747 tcp:4747`, puis mets
  `"camera_dessus": "http://127.0.0.1:4747/video"`.
- **Client Windows DroidCam** (site dev47apps) : il crée une webcam virtuelle. Avec le client **connecté et
  qui affiche ton image**, lance `py app.py --lister`. Ouvre `cameras_trouvees/` pour voir quelle source est
  le téléphone, puis mets-la dans `camera_dessus`, ex. `"msmf:1"`. Le backend compte : sur ce PC, DirectShow
  plante sur l'index 1, MSMF l'ouvre. Ferme le **client** avant de lancer `app.py` si tu passes par l'URL.

L'IP du téléphone peut changer d'un jour à l'autre (DHCP). Si la vue du dessus est rouge, revérifie
l'IP affichée dans l'appli. La version gratuite est limitée à 640×480, c'est la résolution du logiciel.

## À vérifier sur le vrai bras (pas sûr à 100 %)
- Registres vitesse 58, charge 60, tension 62, temp 63, moving 66 et courant 69 : ils viennent de la
  table STS de LeRobot, pas de `docs/`. L'unité du courant (≈ 6,5 mA) n'est pas vérifiée.
- `Acceleration = 20` (adr. 41) pour des mouvements doux : ajuste dans `config.json` si c'est trop
  mou ou trop sec.
- Seuil « caméra déplacée » = 12 (différence moyenne de gris 0–255) : à régler après quelques sessions.
