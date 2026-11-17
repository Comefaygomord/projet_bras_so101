# Historique et décisions

- **Budget initial** : 200 € pour le bras, servos compris. Je n'ai pas de fer à souder, donc j'utilise des cartes avec barrettes pré-soudées.
- **Pico → RP2350-Plus** : la Raspberry Pi Pico n'était pas détectée par le PC, même avec BOOTSEL. Je l'ai remplacée par la Waveshare RP2350-Plus.
- **Structure** : j'ai choisi le repo SO-101 (TheRobotStudio/SO-ARM100). Je le modifie par script (CadQuery / trimesh) plutôt qu'à la main dans Fusion 360 (version gratuite).
- **Support caméra** :
  - Variante A : bossage vissé sur la mâchoire.
  - Variante B : plateau surélevé sur le poignet.
  - Variante C : socle collé sous le doigt fixe.
  - Variante D : socle collé **sur** la mâchoire mobile. **C'est celle que j'ai retenue**, avec la caméra au-dessus et non en dessous.
  - L'équerre caméra a des trous espacés de 15 mm, avec des vis M2 × 8 (tête 5 mm) ; l'équerre fait environ 2,5 mm d'épaisseur.
- **Impression** : le RP lab de Nottingham imprime les pièces (contact Mark Hardy). Je fournis le filament, du Bambu Lab PLA Tough+ 1 kg.
  La pièce 00 est un gabarit de test (*fit test gauge*) pour vérifier l'emboîtement des servos avant de tout imprimer.
- **Servo** : l'axe de sortie est décentré sur la longueur du boîtier. Le câble sort du côté opposé.
- **10 nov. 2026** : bras assemblé. IDs attribués avec `setup_servos.py`, gestes appris et rejoués avec `apprendre_rejouer.py`.
  Mark Hardy a évoqué avoir peut-être besoin d'un robot pour des tests, et je lui ai envoyé une vidéo.
- **12 nov. 2026** :
  - Montage breadboard de la caméra terminé, mais non fonctionnel. Je mets la caméra en pause.
  - Création de `calibrer_bras.py`.
