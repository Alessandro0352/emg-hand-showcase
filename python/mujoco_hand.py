"""M5: the hand in MuJoCo, driven by the same commands as virtual_hand.py
(b"C,0.40\n", b"O,1.00\n", b"S,0\n"), with the same rules as the firmware:
speed limit and 200 ms watchdog. The simulation follows the real clock."""
import time
import numpy as np
import mujoco
import mujoco.viewer

SERVO_OPEN, SERVO_CLOSED = 0.0, 110.0   # servo angle in the simulation [degrees] (closed at 108.6 with the new finger)
MAX_RATE = 120.0 * 110.0 / 130.0         # degrees per second: open -> closed in 1.08 s, like the firmware
WATCHDOG = 0.2                          # seconds without commands -> stop


class MujocoHand:
    def __init__(self, xml="../sim/mano_reale.xml"):   # real cords and elastics (mano.xml = ideal hand)
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.pos, self.dir, self.speed = SERVO_OPEN, "S", 0.0
        self.line = ""
        self.t0 = self.last_cmd = self.last_update = time.perf_counter()

    def write(self, data):
        """Same interface as a serial port: receives b"C,0.40\\n" and similar."""
        self.line += data.decode()
        while "\n" in self.line:
            cmd, self.line = self.line.split("\n", 1)
            self._update()
            if cmd[:1] in ("C", "O", "S"):
                self.dir = cmd[0]
                self.speed = min(max(float(cmd[2:] or 0), 0.0), 1.0)
                self.last_cmd = self.last_update
        self._update()
        return len(data)

    def _update(self):
        now = time.perf_counter()
        moving_until = min(now, self.last_cmd + WATCHDOG)   # after the watchdog the hand holds still
        dt = max(0.0, moving_until - self.last_update)
        sign = {"C": 1, "O": -1}.get(self.dir, 0)
        self.pos = min(max(self.pos + sign * self.speed * MAX_RATE * dt, SERVO_OPEN), SERVO_CLOSED)
        self.last_update = now
        self.data.ctrl[0] = np.radians(self.pos)            # the servo goes to this angle
        while self.data.time < now - self.t0:              # simulate until we reach the clock
            mujoco.mj_step(self.model, self.data)
        if self.viewer.is_running():
            self.viewer.sync()

    def close(self):
        self.viewer.close()


if __name__ == "__main__":
    hand = MujocoHand()
    plan = [("C", 0.5, 2.0), ("S", 0.0, 1.0), ("O", 1.0, 1.5), ("C", 1.0, 1.5), ("O", 1.0, 1.5)]
    for d, speed, seconds in plan:
        print(f"{d},{speed:.2f} per {seconds} s")
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            hand.write(f"{d},{speed:.2f}\n".encode())    # 20 commands per second, like the decoder
            time.sleep(0.05)
        servo = np.degrees(hand.data.joint("servo").qpos[0])
        print(f"   comandato {hand.pos:5.1f} gradi, servo {servo:5.1f} gradi")
    print("Watchdog: un solo C,1.00 e poi silenzio per 1 s")
    start = hand.pos
    hand.write(b"C,1.00\n")
    t_end = time.perf_counter() + 1.0
    while time.perf_counter() < t_end:
        hand.write(b"")                                  # no command: only lets the simulation run
        time.sleep(0.05)
    print(f"   la mano si e' mossa di {hand.pos - start:.1f} gradi (senza watchdog: circa 88)")
    hand.close()