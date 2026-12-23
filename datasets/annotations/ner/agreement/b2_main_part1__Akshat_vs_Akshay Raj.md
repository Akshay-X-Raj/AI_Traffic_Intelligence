# Disagreements — b2_main_part1: Akshat vs Akshay Raj

100 records done by both (1693 tokens); identical span sets in 86. Entity F1 overall 0.9576 (95% CI [0.9315, 0.9793]). Token BIO Cohen's κ = 0.9561; coarse-label Cohen's κ = 0.9622.

| Label | F1 | support (Akshat) |
|---|---|---|
| ALL | 0.9576 | 422 |
| ROAD | 1.0000 | 98 |
| LOC | 0.9485 | 146 |
| INCIDENT | 0.9406 | 99 |
| SEVERITY | 0.8800 | 12 |
| DURATION | nan | 0 |
| LANES | 0.9559 | 67 |

Resolve each record below, then save the agreed version (same JSONL format, annotator = 'adjudicated') into `datasets/annotations/ner/adjudicated/`.

### A-2089299

> #1 amd #3 lane blocked due to accident on CA-210 Eastbound at Exit 71 Riverside Ave.

- only Akshat: LANES “#3 lane blocked”
- only Akshay Raj: LANES “#1 amd #3 lane blocked”

### A-2522662

> School bus accident on Wigeon Way at Pintail Dr.

- only Akshat: INCIDENT “accident”
- only Akshay Raj: INCIDENT “School bus accident”

### A-4992614

> Closed road from Wood Rd (Cajalco Rd) to Clark St (Cajalco Rd) due to accident.

- only Akshat: LANES “Closed”
- only Akshay Raj: LANES “Closed road”

### A-6457471

> I215 N SO ALESSANDRO BLVD. 610-410 LNS CLR // H X3 [Shared]

- only Akshat: LOC “N SO ALESSANDRO BLVD”
- only Akshay Raj: LOC “ALESSANDRO BLVD”; LANES “LNS CLR”

### A-6487913

> ***1- 180. [Notification] [CHP]-Problem changed from 1179-Trfc Collision-1141 Enrt to 20002-Hit and Run No Injuries [Shared]

- only Akshat: INCIDENT “Collision”; SEVERITY “Injuries”
- only Akshay Raj: INCIDENT “Trfc Collision”; INCIDENT “Hit and Run”; SEVERITY “No Injuries”

### A-6494798

> I/S. [Notification] [CHP]-CORR 1020 WILL BE BRIMHALL AND SUPERIOR / 1125 [Shared]

- only Akshat: LOC “BRIMHALL AND SUPERIOR”
- only Akshay Raj: LOC “BRIMHALL”; LOC “SUPERIOR”

### A-6617421

> I215 S NO BOX SPRINGS RD. [Notification] [CHP]-INVD ADV HE IS SB 215 JNO CENTRAL - PULLING TO RS NOW [Shared]

- only Akshat: LOC “S NO BOX SPRINGS RD”
- only Akshay Raj: LOC “BOX SPRINGS RD”

### A-670887

> #4 lane blocked due to crash on I-5 Northbound at Exit 36 CR-S6 Via De La Valle.

- only Akshat: LOC “Exit 36 CR-S6”
- only Akshay Raj: LOC “Exit 36 CR-S6 Via De La Valle”

### A-6823644

> I5 N CRISTIANITOS. [Notification] [CHP]-Problem changed from 1183-Trfc Collision-Unkn Inj to 1182-Trfc Collision-No Inj by CHP

- only Akshat: INCIDENT “Collision”; INCIDENT “Collision”
- only Akshay Raj: INCIDENT “Trfc Collision”; INCIDENT “Trfc Collision”; SEVERITY “No Inj”

### A-6858630

> WB 210 JEO 605. WHI CHEV MALIBU AND SIL TOYT COA BLKG #1 LN[Shared]

- only Akshat: LOC “1 LN”
- only Akshay Raj: LANES “BLKG #1 LN”

### A-6938007

> JWO. 2 VEH TC - RP IN #1 LN BLK TOYT TAC VS TOYT SEDAN #1 LN [Shared]

- only Akshat: LOC “1 LN”; LOC “1 LN”
- only Akshay Raj: INCIDENT “TC”

### A-7467774

> At CA-25/Airline Hwy - Accident. Single alternate lane traffic.

- only Akshat: LOC “CA-25/Airline”
- only Akshay Raj: LOC “CA-25”; LOC “Airline Hwy”

### A-912483

> #2 lane blocked and right hand shoulder blocked due to accident and Bear on road on I-80 Westbound before Castle Peak Rd.

- only Akshat: —
- only Akshay Raj: INCIDENT “Bear on road”

### A-93936

> #2 lane blocked due to light pole in the road and accident on Susana Rd Southbound at I-710.

- only Akshat: —
- only Akshay Raj: INCIDENT “light pole in the road”
