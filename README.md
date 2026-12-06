# emg-hand — controllo mioelettrico di una mano sottoattuata

Una mano protesica a basso costo, comandata dai muscoli dell'avambraccio.
**4 canali EMG** → classificatore **LDA** con **accumulo dell'evidenza** → **un solo servo** che tira dei tendini
e chiude le cinque dita attraverso un differenziale.

Domanda di ricerca: il *limb position effect*, cioè quanto cala l'accuratezza quando il braccio
cambia posizione rispetto a quella in cui il classificatore è stato addestrato.

![Mano simulata in MuJoCo comandata dal decoder EMG](media/demo_mujoco.png)

## Stato del progetto

| Fase | Contenuto | Stato |
|---|---|---|
| 1 | Baseline offline su NinaPro DB2 (10 soggetti, 4 classi, 12 vs 4 canali) | ✅ fatto |
| 2 | Catena in tempo reale (lettura seriale, decoder, comandi) provata senza hardware | ✅ fatto |
| CAD | Mano in Onshape: dita a 3 falangi, pollice, puleggia, differenziale a barre | ✅ fatto |
| Sim | Mano completa in MuJoCo con filo, elastici e differenziale; guidata dal decoder | ✅ fatto |
| 3-5 | Hardware: elettrodi, Arduino, stampa 3D e servo | ⏳ prossimo |
| 6 | Dataset in più posizioni del braccio (limb position effect) | ⏳ prossimo |

## Come funziona

```
EMG (4 canali) ─► filtri ─► finestre 200 ms / passo 50 ms ─► feature nel dominio del tempo
      ─► standardizzazione + LDA ─► accumulo dell'evidenza (α = 0,3, soglia 0,7)
      ─► comando: riposo / apri / pugno / polso ─► servo ─► tendini ─► dita
```

- **Movimenti** (NinaPro DB2, esercizio B): riposo, pugno, abduzione di tutte le dita ("apri"), flessione del polso.
- **Canali**: flessore ed estensore delle dita, più due elettrodi dell'anello sui due lati dell'avambraccio.
- **Accumulo dell'evidenza**: invece di obbedire a ogni finestra, il decoder somma le probabilità nel tempo
  e dà il comando solo quando è abbastanza sicuro. Meno comandi sbagliati, al prezzo di un piccolo ritardo.

## Risultati della fase 1 (NinaPro DB2, soggetti 1-10)

LDA, validazione *leave-one-repetition-out*.

| | 12 canali | 4 canali | 4 canali, filtro causale | 4 canali, per comando |
|---|---|---|---|---|
| Accuratezza (media ± dev. std) | 0,955 ± 0,048 | 0,938 ± 0,062 | 0,937 ± 0,063 | 0,900 ± 0,037 |

- Passare da **12 a 4 canali** costa meno di 2 punti: un sistema economico è realistico.
- Il **filtro causale**, necessario in tempo reale, non costa praticamente nulla.
- Tempo medio per decidere un comando: **0,19 ± 0,07 s**.
- **Attenzione**: il riposo è circa il 91% delle finestre, quindi l'accuratezza "per finestra" è gonfiata.
  L'accuratezza bilanciata è **0,72**, e l'errore principale è un movimento scambiato per riposo
  (non un movimento scambiato per un altro).

Output completi in [`results/`](results/).

## Simulazione in MuJoCo

Prima di stampare, tutta la mano è stata modellata in MuJoCo: servo, puleggia, filo nei canali delle falangi,
due barre del differenziale ed elastici di ritorno. I segnali NinaPro passano nella catena del decoder e
i comandi muovono la mano simulata.

La simulazione ha trovato un difetto reale del CAD prima della stampa: il canale del filo, passando dietro il
perno, bloccava il dito a circa 15°. Il canale è stato corretto in Onshape e il modello rifatto.

| Mano aperta (CAD) | Mano chiusa (CAD) |
|---|---|
| ![](media/cad_mano_aperta.png) | ![](media/cad_mano_chiusa.png) |

## Struttura del repository

```
python/                    codice (gli script si lanciano da questa cartella)
├─ emg.py                  filtri, finestre, feature
├─ ninapro_baseline.py     fase 1: baseline LDA su NinaPro
├─ ninapro_to_npz.py       prepara i dati NinaPro per la prova in tempo reale
├─ train_model.py          addestra e salva il modello
├─ decoder.py              decoder in tempo reale con accumulo dell'evidenza
├─ serial_reader.py        lettura dei pacchetti dalla scheda (o da una scheda finta)
├─ fake_board.py           scheda finta che rimanda un file registrato
├─ replay_eval.py          valuta il decoder su una registrazione
├─ realtime_control.py     catena completa: segnale → decoder → mano
├─ virtual_hand.py         mano 2D semplice (matplotlib)
├─ mujoco_hand.py          mano MuJoCo comandata dal decoder
├─ demo_video.py           demo per il video
├─ finger_model.py         modello del dito (tendine ed elastico)
├─ make_alternating.py     sequenza di prova chiudi/apri
└─ sim_dito.py, sim_dito_oggetto.py, sim_mano.py   prove MuJoCo
sim/                       modelli MuJoCo (MJCF)
results/                   risultati della fase 1
media/                     immagini
```

I file CAD (STL) e le mesh della simulazione non sono pubblicati: `mano.xml`, `mano_reale.xml`,
`dito_cad.xml` e `dito_reale.xml` sono qui da leggere, ma senza le mesh non si aprono.
`dito.xml` e `dito_oggetto.xml` funzionano da soli. I dati NinaPro vanno scaricati dal sito ufficiale.

## Strumenti

Python (NumPy, SciPy, scikit-learn), MuJoCo, Onshape, Arduino.

## Riferimenti

- Atzori M. et al., *Electromyography data for non-invasive naturally-controlled robotic hand prostheses*,
  Scientific Data, 2014 (NinaPro).

---

© 2026 Alessandro0352. Tutti i diritti riservati.
Il codice è pubblicato per essere letto. Per riutilizzarlo serve il mio permesso.
