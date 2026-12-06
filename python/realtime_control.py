"""Closes the loop. Usage with hardware:
    python realtime_control.py COM5 COM6 ../models/model.joblib ../results/run1.npy
Without hardware (fake board + virtual hand):
    python realtime_control.py fake:../data/sim/S1_test.npz virtual ../models/sim.joblib ../results/sim_run1.npy"""
import sys, time
import numpy as np, joblib, serial
from serial_reader import PacketReader
from decoder import Decoder
from virtual_hand import VirtualHand
from mujoco_hand import MujocoHand

COMMAND = {0: "S", 1: "C", 2: "O", 3: "S"}   # rest, close, open, wrist (no wrist motor: stop)

acq = PacketReader(sys.argv[1])
if sys.argv[2] == "virtual":
    act = VirtualHand(truth=acq.board.current_label if acq.board else None)
elif sys.argv[2] == "mujoco":
    act = MujocoHand()
else:
    act = serial.Serial(sys.argv[2], 115200, timeout=0)
dec = Decoder(joblib.load(sys.argv[3]))
log = []

time.sleep(2.0); acq.read()                   # real boards reset when the port opens
print("Controllo attivo. Ctrl+C per fermare.")
try:
    while True:
        block = acq.read()
        if len(block) == 0:
            if acq.board is not None and acq.board.finished():
                break                         # the fake board has replayed the whole file
            continue
        t_rx = time.perf_counter()
        for cls, speed, D in dec.update(block[:, 1:5]):
            cmd = COMMAND[int(cls)]
            act.write(f"{cmd},{speed:.2f}\n".encode())
            t_tx = time.perf_counter()
            log.append([t_rx, t_tx, cls, speed, *D])
            if not isinstance(act, VirtualHand) and len(log) % 10 == 0:
                print(f"classe {int(cls)} comando {cmd} velocita {speed:.2f}")
except KeyboardInterrupt:
    pass
finally:
    act.write(b"S,0\n")
    acq.close(); act.close()

log = np.array(log)
np.save(sys.argv[4], log)
print(f"Pacchetti persi: {acq.lost}")
if len(log):
    proc = 1000 * (log[:, 1] - log[:, 0])
    print(f"Tempo di elaborazione: mediana {np.median(proc):.1f} ms, 95-esimo percentile {np.percentile(proc, 95):.1f} ms")
    print(f"Ritardo del controllore stimato: {100 + np.median(proc):.0f} ms (mezza finestra + elaborazione)")