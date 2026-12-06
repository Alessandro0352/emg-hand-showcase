"""Demo for the video: MuJoCo hand + a side panel with the requested movement,
the recognised movement and the 4 EMG channels.
    python demo_video.py fake:../data/sim/S1_test.npz ../models/sim.joblib"""
import sys, time
import numpy as np, joblib
import matplotlib.pyplot as plt
from serial_reader import PacketReader
from decoder import Decoder
from mujoco_hand import MujocoHand

COMMAND = {0: "S", 1: "C", 2: "O", 3: "S"}   # same as realtime_control.py
NAMES = {-1: "-", 0: "REST", 1: "CLOSE HAND", 2: "OPEN HAND", 3: "WRIST FLEXION"}
SHOW = 3000                                  # EMG samples on screen (3 s at 1 kHz)

acq = PacketReader(sys.argv[1])
hand = MujocoHand()
cam = hand.viewer.cam                 # fixed camera: three-quarter view, slightly from above
cam.lookat[:] = [-0.01, -0.01, -0.025]
cam.azimuth, cam.elevation, cam.distance = 140, -25, 0.26
dec = Decoder(joblib.load(sys.argv[2]))

# --- the side panel
plt.rcParams["toolbar"] = "None"
plt.ion()                                    # interactive: the window does not block the program
fig = plt.figure(figsize=(6, 7), facecolor="white")
txt_req = fig.text(0.05, 0.92, "", fontsize=22, fontweight="bold")
txt_rec = fig.text(0.05, 0.84, "", fontsize=22, fontweight="bold")
axs = [fig.add_axes([0.08, 0.06 + i * 0.18, 0.88, 0.15]) for i in range(4)]
emg = np.zeros((SHOW, 4))
lines = []
for i, ax in enumerate(axs):
    lines.append(ax.plot(emg[:, i], lw=0.6, color="C0")[0])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel(f"EMG {4 - i}", fontsize=10)
fig.text(0.05, 0.77, "Muscle signals (last 3 s)", fontsize=12, color="0.4")
plt.show()

time.sleep(2.0); acq.read()
cls, last_draw = 0, 0.0
print("Demo attiva. Ctrl+C per fermare.")
try:
    while True:
        block = acq.read()
        if len(block) == 0:
            if acq.board.finished():
                break
            continue
        emg = np.vstack([emg, block[:, 1:5]])[-SHOW:]          # keep only the last 3 s
        for cls, speed, D in dec.update(block[:, 1:5]):
            hand.write(f"{COMMAND[int(cls)]},{speed:.2f}\n".encode())
        now = time.perf_counter()
        if now - last_draw > 0.1:                              # redraw 10 times per second
            last_draw = now
            truth = acq.board.current_label()
            ok = truth == int(cls) or truth == -1
            txt_req.set_text(f"Requested:   {NAMES[truth]}")
            txt_rec.set_text(f"Recognised: {NAMES[int(cls)]}")
            txt_rec.set_color("green" if ok else "red")
            for i in range(4):
                y = emg[:, 3 - i]
                lines[i].set_ydata(y)
                lo, hi = y.min(), y.max()
                axs[i].set_ylim(lo - 1e-6, hi + 1e-6)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()                          # lets the window redraw
except KeyboardInterrupt:
    pass
finally:
    hand.write(b"S,0\n")
    c = hand.viewer.cam; print("CAMERA", list(c.lookat), c.azimuth, c.elevation, c.distance)
    acq.close(); hand.close()