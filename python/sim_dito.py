"""M1: the finger in MuJoCo compared with finger_model.py (finger in the air).
The tendon force T grows step by step; at every step the simulation runs until the
finger stops, then the angles are compared with theta = T*R/K (max 80 degrees).
Usage (from the python folder): python sim_dito.py"""
import numpy as np
import matplotlib.pyplot as plt
import mujoco

R = np.array([5.5, 5.0, 4.0])   # tendon moment arms [mm], as in finger_model.py
K = 60.0                         # spring stiffness [N*mm/rad]
THETA_MAX = np.radians(80)       # joint limit [rad]

model = mujoco.MjModel.from_xml_path("../sim/dito.xml")
data = mujoco.MjData(model)

forces = np.arange(0, 20.5, 0.5)            # tendon force [N]
sim, theory = [], []
for T in forces:
    data.ctrl[0] = T                         # the motor pulls with T newton
    for _ in range(1500):                    # 1.5 s of simulation: the finger settles
        mujoco.mj_step(model, data)
    sim.append(np.degrees(data.qpos[:3]))    # the 3 joint angles [degrees]
    theory.append(np.degrees(np.minimum(T * R / K, THETA_MAX)))
sim, theory = np.array(sim), np.array(theory)

print("Differenza massima simulazione - teoria:", round(np.abs(sim - theory).max(), 2), "gradi")

names = ["giunto 1 (prossimale)", "giunto 2 (media)", "giunto 3 (distale)"]
for i, c in enumerate(["C0", "C1", "C2"]):
    plt.plot(forces, theory[:, i], "-", color=c, label=f"{names[i]}: finger_model")
    plt.plot(forces, sim[:, i], "o", color=c, ms=4, label=f"{names[i]}: MuJoCo")
plt.xlabel("forza sul filo T [N]"); plt.ylabel("angolo [gradi]")
plt.title("Dito in aria: MuJoCo contro finger_model.py")
plt.legend(fontsize=8); plt.grid(alpha=0.3)
plt.show()