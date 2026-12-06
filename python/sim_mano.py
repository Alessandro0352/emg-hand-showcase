"""M3: checks on the whole hand in MuJoCo (differential with bars 20/10).
1) The servo turns slowly: each finger must get 1/3 of the cord force (T/3),
   and the whole hand must be closed at about 109 degrees of servo.
2) The index is blocked at 10 degrees: middle and thumb must keep closing.
Usage (from the python folder): python sim_mano.py"""
import numpy as np
import mujoco

R_PULLEY = 0.011          # pulley radius [m]
K = 0.06                  # spring stiffness [N*m/rad]

model = mujoco.MjModel.from_xml_path("../sim/mano.xml")
data = mujoco.MjData(model)


def angle(name):
    """Angle of a joint, in degrees."""
    return np.degrees(data.joint(name).qpos[0])


def settle(servo_deg, steps=1500):
    """Send the servo to an angle and let the hand settle."""
    data.ctrl[0] = np.radians(servo_deg)
    for _ in range(steps):
        mujoco.mj_step(model, data)


print("1) Chiusura libera")
for servo_deg in [20, 40, 60]:
    settle(servo_deg)
    T = data.actuator_force[0] / R_PULLEY                 # cord force [N] = servo torque / radius
    expected = np.degrees(0.0056 * (T / 3) / K)           # angle of joint 1 if the finger gets T/3
    print(f"  servo {servo_deg} gradi: filo T = {T:.1f} N | giunto 1 di indice {angle('indice1'):.1f}, "
          f"medio {angle('medio1'):.1f}, pollice {angle('pollice1'):.1f} | atteso con T/3: {expected:.1f}")

for servo_deg in np.arange(60, 120, 0.5):                  # find when every joint reaches 79 degrees
    settle(servo_deg, 300)
    fingers = ["indice1", "indice2", "indice3", "medio1", "medio2", "medio3", "pollice1", "pollice2"]
    if all(angle(j) >= 79 for j in fingers):
        print(f"  mano tutta chiusa con il servo a {angle('servo'):.1f} gradi")
        break

print("2) Indice bloccato a 10 gradi")
mujoco.mj_resetData(model, data)
for j in ["indice1", "indice2", "indice3"]:
    model.jnt_range[model.joint(j).id] = [0, np.radians(10)]
settle(115, 3000)
print(f"  indice {angle('indice1'):.0f} / {angle('indice2'):.0f} / {angle('indice3'):.0f} gradi")
print(f"  medio  {angle('medio1'):.0f} / {angle('medio2'):.0f} / {angle('medio3'):.0f} gradi")
print(f"  pollice {angle('pollice1'):.0f} / {angle('pollice2'):.0f} gradi")
print(f"  barra B inclinata di {angle('barra_b_rot'):.0f} gradi, servo fermo a {angle('servo'):.0f} gradi")