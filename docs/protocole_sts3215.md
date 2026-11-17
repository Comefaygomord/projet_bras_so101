# Protocole Feetech STS3215 / Waveshare ST3215 (bus série half-duplex, 1 Mbps)

## Paquet
```
Instruction : FF FF  ID  LEN  INSTR  P1..Pn  CHK
Réponse     : FF FF  ID  LEN  ERR    D1..Dn  CHK
```
- Le champ LEN compte les paramètres (ou les données) + 2.
- Calcul du checksum : $\text{CHK} = \lnot(\text{ID}+\text{LEN}+\text{INSTR}+\sum P_i) \;\&\; \text{0xFF}$.
- Les valeurs sur 2 octets sont en **little-endian** (octet de poids faible d'abord).
- ID 0xFE = *broadcast* : aucun servo ne répond.

| Instruction | Code | Paramètres |
|---|---|---|
| PING | 0x01 | aucun |
| READ | 0x02 | adresse, nb d'octets |
| WRITE | 0x03 | adresse, données… |
| SYNC_WRITE | 0x83 | adresse, longueur L, puis pour chaque servo : ID + L octets (pas de réponse) |

## Table de contrôle (adresses utilisées)
| Adr. | Taille | Nom | Remarque |
|---|---|---|---|
| 5 | 1 | ID | EEPROM |
| 9 | 2 | Min_Position_Limit | EEPROM |
| 11 | 2 | Max_Position_Limit | EEPROM |
| 31 | 2 | Homing_Offset | EEPROM, signe-magnitude (signe = bit 11) ; position lue = brute − offset |
| 40 | 1 | Torque_Enable | 0 = bras libre |
| 41 | 1 | Acceleration | |
| 42 | 2 | Goal_Position | puis 2 octets temps, 2 octets vitesse (bloc de 6 pour le sync write) |
| 55 | 1 | Lock | 0 = EEPROM écrivable, 1 = verrouillée |
| 56 | 2 | Present_Position | signe sur le bit 15 |

## Conventions
- 4096 pas/tour, soit $\approx 0{,}088°$ par pas. Le centre est à 2048.
- Pour écrire en EEPROM : Lock = 0, écrire, puis Lock = 1.
- Sous Windows, la latence USB impose quelques réessais sur les lectures (déjà géré dans les scripts).
