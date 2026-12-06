"""Phase 2 (no hardware): a virtual hand that obeys the same commands and the same
rules as the actuator firmware (limits, speed, 200 ms watchdog), drawn in the terminal."""
import sys, time

POS_OPEN, POS_CLOSED = 20.0, 150.0     # degrees, as in the firmware
MAX_RATE = 120.0                       # degrees per second
WATCHDOG = 0.2                         # seconds without commands -> stop

NAMES = {-1: "-", 0: "RIPOSO", 1: "CHIUDI", 2: "APRI", 3: "POLSO"}


class VirtualHand:
    def __init__(self, truth=None):
        self.pos, self.dir, self.speed = POS_OPEN, "S", 0.0
        self.last_cmd = self.last_update = self.last_draw = time.perf_counter()
        self.line = ""
        self.truth = truth                 # optional function returning the true class

    def write(self, data):
        """Same interface as a serial port: receives b"C,0.40\\n" and similar."""
        self.line += data.decode()
        while "\n" in self.line:
            cmd, self.line = self.line.split("\n", 1)
            self._update()
            if cmd[:1] in ("C", "O", "S"):
                self.dir = cmd[0]
                self.speed = min(max(float(cmd[2:] or 0), 0.0), 1.0)
                self.last_cmd = time.perf_counter()
        self._update()
        self._draw()
        return len(data)

    def _update(self):
        now = time.perf_counter()
        moving_until = min(now, self.last_cmd + WATCHDOG)   # after the watchdog the hand holds still
        dt = max(0.0, moving_until - self.last_update)
        sign = {"C": 1, "O": -1}.get(self.dir, 0)
        self.pos = min(max(self.pos + sign * self.speed * MAX_RATE * dt, POS_OPEN), POS_CLOSED)
        self.last_update = now

    def _draw(self):
        now = time.perf_counter()
        if now - self.last_draw < 0.1:             # 10 times per second is enough
            return
        self.last_draw = now
        frac = (self.pos - POS_OPEN) / (POS_CLOSED - POS_OPEN)
        bar = "#" * int(round(20 * frac)) + "." * (20 - int(round(20 * frac)))
        truth = f" | vero: {NAMES.get(self.truth(), '?'):6s}" if self.truth else ""
        sys.stdout.write(f"\rMano [{bar}] {100 * frac:3.0f}% chiusa | comando {self.dir} {self.speed:.2f}{truth} ")
        sys.stdout.flush()

    def close(self):
        sys.stdout.write("\n")