"""Phase 2 (no hardware): simplified quasi-static model of one tendon-driven finger.
The tendon tension T grows step by step. Every free joint sits where tendon torque and
spring balance (theta = T*r/k). When a phalanx touches the object, that joint and the
ones before it stop; the following joints keep closing. Usage: python finger_model.py"""
import numpy as np
import matplotlib.pyplot as plt

# ----- parameters to change (the same numbers you choose in Passo 4.2) -----
L = np.array([45.0, 30.0, 25.0])  # phalanx lengths [mm]
R = np.array([5.5, 5.0, 4.0])     # tendon moment arms [mm]
K = np.array([60.0, 60.0, 60.0])  # return spring stiffness [N*mm/rad]
THETA_MAX = np.radians(80)        # joint limit [rad]
THICK = 8.0                       # half thickness of the finger [mm]
OBJECT = (25.0, -55.0, 15.0)      # object: centre x, centre y, radius [mm]; None = grasp in the air
T_MAX, T_STEP = 30.0, 0.05        # tendon tension range [N]
PULLEY_ANGLE = np.radians(130)    # useful servo rotation [rad]


def joints(theta):
    """Coordinates of base, joints and fingertip. The finger points along +x and closes towards -y."""
    pts, ang = [np.zeros(2)], 0.0
    for li, th in zip(L, theta):
        ang -= th
        pts.append(pts[-1] + li * np.array([np.cos(ang), np.sin(ang)]))
    return np.array(pts)


def touches(p0, p1):
    """True if the segment p0-p1, thickened by THICK, overlaps the object."""
    if OBJECT is None:
        return False
    c, rad = np.array(OBJECT[:2]), OBJECT[2]
    d = p1 - p0
    t = np.clip(np.dot(c - p0, d) / np.dot(d, d), 0, 1)
    return np.linalg.norm(p0 + t * d - c) < rad + THICK


theta, blocked, history, first_contact = np.zeros(3), np.zeros(3, bool), [], {}
for T in np.arange(0, T_MAX, T_STEP):
    new = np.where(blocked, theta, np.minimum(T * R / K, THETA_MAX))
    pts = joints(new)
    hit = [touches(pts[i], pts[i + 1]) for i in range(3)]
    if any(hit):                                  # contact: this phalanx and the ones before it stop here
        i = max(k for k in range(3) if hit[k])    # most distal phalanx in contact
        blocked[:i + 1] = True
        for k in range(3):
            if hit[k]:
                first_contact.setdefault(k, T)
        new = np.where(blocked, theta, new)
    theta = new
    history.append((T, theta.copy()))
    if np.all(blocked | (theta >= THETA_MAX)):    # every joint is stopped by the object or by its limit
        break

T_end, theta_end = history[-1]
excursion = np.sum(R * theta_end)                 # tendon shortening [mm]
print("Angoli finali [gradi]:", np.round(np.degrees(theta_end), 1))
print("Tensione per arrivare qui:", round(T_end, 2), "N")
for k in sorted(first_contact):
    print(f"Falange {k + 1} a contatto da T = {first_contact[k]:.2f} N")
print(f"Accorciamento del tendine: {excursion:.1f} mm -> raggio minimo della puleggia {excursion / PULLEY_ANGLE:.1f} mm")

fig, ax = plt.subplots(figsize=(6, 5))
if OBJECT is not None:
    ax.add_patch(plt.Circle(OBJECT[:2], OBJECT[2], color="0.85"))
for T, th in history[:: max(1, len(history) // 6)] + [history[-1]]:
    p = joints(th)
    ax.plot(p[:, 0], p[:, 1], "-o", ms=3, label=f"T = {T:.1f} N")
ax.set_aspect("equal"); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
ax.legend(fontsize=8); ax.set_title("Chiusura del dito al crescere della tensione")
plt.show()