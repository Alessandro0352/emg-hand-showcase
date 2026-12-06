"""M1: the finger in MuJoCo closing on the object of finger_model.py.
The tendon force T grows slowly; the script records which phalanx touches the object
and from which force, and the joint angles at every force.
Usage (from the python folder): python sim_dito_oggetto.py"""
import numpy as np
import matplotlib.pyplot as plt
import mujoco

model = mujoco.MjModel.from_xml_path("../sim/dito_oggetto.xml")
data = mujoco.MjData(model)
phalanges = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("g1", "g2", "g3")]

forces = np.arange(0, 15.01, 0.05)          # tendon force [N], small steps
angles, first_contact = [], {}
for T in forces:
    data.ctrl[0] = T
    for _ in range(200):                     # 0.2 s: enough for a small step of force
        mujoco.mj_step(model, data)
    angles.append(np.degrees(data.qpos[:3]))
    for c in data.contact[:data.ncon]:       # every contact found in this instant
        for k, g in enumerate(phalanges):
            if g in (c.geom1, c.geom2):
                first_contact.setdefault(k, T)
angles = np.array(angles)

for k in sorted(first_contact):
    print(f"Falange {k + 1} a contatto da T = {first_contact[k]:.2f} N")
i = np.argmin(np.abs(forces - 10.45))
print("Angoli a T = 10.45 N [gradi]:", np.round(angles[i], 1))

for k in range(3):
    plt.plot(forces, angles[:, k], label=f"giunto {k + 1}")
for k, T in first_contact.items():
    plt.axvline(T, color="0.6", ls="--")
    plt.text(T, 2, f" falange {k + 1} tocca", rotation=90, va="bottom", fontsize=8)
plt.xlabel("forza sul filo T [N]"); plt.ylabel("angolo [gradi]")
plt.title("Dito sull'oggetto in MuJoCo")
plt.legend(); plt.grid(alpha=0.3)
plt.show()
