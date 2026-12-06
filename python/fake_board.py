"""Phase 2 (no hardware): a fake acquisition board. It replays a recording in real time
and sends exactly the same 18-byte packets as the firmware, through a virtual serial
port inside Python (VirtualPort). Optional '@p' at the end of the name drops each byte with
probability p, to test resynchronisation: "fake:../data/sim/S1_test.npz@0.0005"."""
import threading, time
import numpy as np


class VirtualPort:
    """The few methods of a serial port that PacketReader uses, backed by a byte buffer."""

    def __init__(self):
        self.buf, self.lock = bytearray(), threading.Lock()

    @property
    def in_waiting(self):
        with self.lock:
            return len(self.buf)

    def write(self, data):
        with self.lock:
            self.buf += data

    def read(self, n):
        if not self.in_waiting:              # a real port waits a little when empty
            time.sleep(0.001)
        with self.lock:
            out = bytes(self.buf[:n])
            del self.buf[:n]
        return out

    def close(self):
        pass


class FakeBoard:
    def __init__(self, spec, fs=1000, block=10):
        path, _, drop = spec.partition("@")
        d = np.load(path)
        self.emg = d["emg"].astype(np.uint16)
        self.acc = d["acc"].astype(np.uint16)
        self.label = d["true_class"] if "true_class" in d else d["label"]   # only for display
        self.drop = float(drop) if drop else 0.0
        self.fs, self.block = fs, block
        self.port = VirtualPort()
        self.i = 0                           # index of the next sample to send
        self.running = True
        self.rng = np.random.default_rng(0)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def packet(self, i):
        fields = [0xA55A, i & 0x3FFF, *self.emg[i], *self.acc[i]]
        return np.array(fields, dtype="<u2").tobytes()

    def current_label(self):
        return int(self.label[min(self.i, len(self.label) - 1)])

    def _run(self):
        t0 = time.perf_counter()
        while self.running and self.i < len(self.emg):
            due = int((time.perf_counter() - t0) * self.fs)   # samples that should exist by now
            if due <= self.i:
                time.sleep(self.block / self.fs / 2)
                continue
            data = b"".join(self.packet(k) for k in range(self.i, min(due, len(self.emg))))
            if self.drop > 0:                                  # simulate a bad cable
                keep = self.rng.random(len(data)) >= self.drop
                data = bytes(np.frombuffer(data, np.uint8)[keep])
            self.port.write(data)
            self.i = min(due, len(self.emg))
        self.running = False

    def finished(self):
        return not self.running

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)