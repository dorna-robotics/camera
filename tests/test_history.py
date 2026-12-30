"""The photo history of a continuous camera (camera/history.py). No camera:
    python tests/test_history.py
"""
import os, sys, threading, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera.history import History, Recording, Shot, MARGIN_S


def fails(fn, *a, **k):
    try:
        fn(*a, **k)
    except (RuntimeError, ValueError):
        return True
    return False


h = History(2, 10)
t0 = 1000.0
for k in range(100):
    t = t0 + k / 30                     # a 30 fps stream, 10 kept
    if h.due(t):
        h.add(Shot(t, b"x", 4, 3))
ts = [s.t for s in h._shots]
assert 0.09 < np.mean(np.diff(ts)) < 0.11, np.mean(np.diff(ts))
newest = ts[-1]
assert newest - ts[0] <= 2 + MARGIN_S
assert h.photo(before=newest - 1.05).t < newest - 1.05 < h.photo(after=newest - 1.05).t
assert len(h.between(newest - 2, newest)) in (20, 21)
assert fails(h.photo, before=t0 - 1), "older than the history"
assert fails(h.photo, after=t0 - 100), "older than the history"
assert fails(h.photo, after=newest + 5, timeout=0.1), "never came"
assert fails(h.photo) and fails(History, 0, 10) and fails(History, 2, 0)
threading.Timer(0.2, lambda: h.add(Shot(newest + 0.5, b"y", 4, 3))).start()
assert h.photo(after=newest + 0.4, timeout=2).jpeg == b"y", "waits for it"
h.add(Shot(5.0, b"z", 4, 3))            # the clock was set back
assert len(h._shots) == 1


class Fake(Recording):
    serial_number, state, grabs, broken = "fake", "ok", 0, False

    def get_all(self):
        self.grabs += 1
        if self.broken:
            raise RuntimeError("no frame")
        return (None,) * 5 + (np.zeros((30, 40, 3), np.uint8), None, None, time.time())


c = Fake()
assert c.history is None and c.grabs == 0
c.record(1, 20)
time.sleep(1.0)
i = c.history.info()
assert 17 <= i["photos"] <= 22, i
c.state = "down"; time.sleep(0.1); n = c.grabs; time.sleep(0.3)
assert c.grabs == n, "a camera that is down is left to its recovery"
c.state = "ok"; time.sleep(0.7)
assert c.grabs > n
c.record(1, 5); assert c.history.fps == 5
c.record_stop(); n = c.grabs; time.sleep(0.3)
assert c.history is None and c.grabs == n

# the OAK's own channels: the newest frame, never one from before a pause
from camera.oak import Oak, _Channel
Oak._taken = staticmethod(lambda f: f)              # a frame is when it was taken


class Q:                                            # as maxSize=1, blocking=False
    f = None
    def createOutputQueue(self, **k): return self
    def tryGet(self): f, self.f = self.f, None; return f
    def get(self, wait):
        end = time.time() + wait.total_seconds()
        while time.time() < end:
            f = self.tryGet()
            if f is not None: return f
            time.sleep(0.005)


q = Q(); ch = _Channel(q)
q.f = 1.0; assert ch.newest(0, 1) == (1.0, 1.0) == ch.newest(0, 1), "for everyone who asks"
q.f = 9.0; assert ch.newest(0, 1)[1] == 9.0, "not the one from before the pause"
assert fails(ch.newest, 9.0, 0.1)
threading.Timer(0.1, lambda: setattr(q, "f", 10.0)).start()
assert ch.newest(9.0, 1)[1] == 10.0, "waits for it"
print("ok")
