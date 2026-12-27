"""A continuous camera: the photos of the last seconds, in memory.

    cam.record(history_s=2, fps=10)      # start; again = new values
    cam.history.photo(before=t)          # the last photo taken before t
    cam.history.photo(after=t)           # the first one taken after t
    cam.history.between(t0, t1)          # every photo of that time
    cam.record_stop()

Without ``record`` a camera is as it always was: a photo when asked.
While it records, asking for a photo (``get_all``) works unchanged.

Photos are kept as JPEG bytes, unpacked only by whoever uses one, and
never written to disk. The OAK compresses each photo itself (``Oak``
gives them as they come); for every other camera the recording thread
takes a photo and compresses it here, which costs this computer
processor time — choose ``fps`` with that in mind.
"""

import collections
import math
import threading
import time

import cv2

JPEG_QUALITY = 95
# Kept beyond ``history_s``: a photo reaches the history a fraction of a
# second after it was taken, and who asks for "the last 2 s" asks a moment
# later — the oldest of them must still be here.
MARGIN_S = 2.0


class Shot(object):
    """One photo: ``jpeg`` bytes, ``t`` (time.time()), ``width`` /
    ``height``, and what the camera says about it (``info``: exposure_us,
    iso, wb_k — only what this camera reports with a photo)."""
    __slots__ = ("t", "jpeg", "width", "height", "info")

    def __init__(self, t, jpeg, width, height, info=None):
        self.t, self.jpeg = float(t), jpeg
        self.width, self.height = int(width), int(height)
        self.info = dict(info or {})


class History(object):
    """The photos of the last ``seconds``, oldest first. One thread adds,
    any thread reads."""

    def __init__(self, seconds, fps):
        self.seconds = float(seconds)
        self.fps = float(fps)
        if not 0 < self.seconds <= 60:
            raise ValueError("history_s must be over 0 and at most 60, got %r" % seconds)
        if not 0 < self.fps <= 60:
            raise ValueError("fps must be over 0 and at most 60, got %r" % fps)
        self._shots = collections.deque()
        self._cv = threading.Condition()

    def due(self, t):
        """Is a photo taken at ``t`` the next one to keep? (The camera may
        stream faster than ``fps``.)"""
        last = self._shots[-1].t if self._shots else None
        return last is None or t < last or t - last >= 0.75 / self.fps

    def add(self, shot):
        with self._cv:
            if self._shots and shot.t < self._shots[-1].t:      # the clock was set back
                self._shots.clear()
            self._shots.append(shot)
            while self._shots[0].t < shot.t - self.seconds - MARGIN_S:
                self._shots.popleft()
            self._cv.notify_all()

    def _wait_past(self, t, timeout):
        """Until a photo taken at or after ``t`` is in (lock held)."""
        end = time.monotonic() + timeout
        while not (self._shots and self._shots[-1].t >= t):
            left = end - time.monotonic()
            if left <= 0:
                raise RuntimeError("camera history: no photo taken after %.3f arrived within %g s" % (t, timeout))
            self._cv.wait(left)

    def photo(self, before=None, after=None, timeout=3.0):
        """The last photo taken at or before ``before``, or the first one
        taken at or after ``after`` (waits for it). Raises when it is no
        longer, or not in time, in the history."""
        if (before is None) == (after is None):
            raise ValueError("photo: give before or after")
        with self._cv:
            if after is not None:
                self._wait_past(after, timeout)
                if self._shots[0].t > after and self._shots[-1].t - after > self.seconds + MARGIN_S:
                    raise RuntimeError("camera history: %.3f is older than the history" % after)
                return next(s for s in self._shots if s.t >= after)
            # one taken after it must be in first: only then is the last
            # one before it known
            self._wait_past(before, timeout)
            found = [s for s in self._shots if s.t <= before]
        if not found:
            raise RuntimeError("camera history: no photo at %.3f any more — it keeps %g s" % (before, self.seconds))
        return found[-1]

    def newest(self, after, timeout=3.0):
        """The last photo, once it is one taken later than ``after``
        (waits for it): for something that looks all the time — never the
        same photo twice, and never behind when looking takes longer than
        a photo."""
        with self._cv:
            self._wait_past(math.nextafter(after, math.inf), timeout)
            return self._shots[-1]

    def between(self, t0, t1, timeout=3.0):
        """Every photo taken from ``t0`` to ``t1`` (waits for the end)."""
        with self._cv:
            self._wait_past(t1, timeout)
            found = [s for s in self._shots if t0 <= s.t <= t1]
        if not found:
            raise RuntimeError("camera history: no photo between %.3f and %.3f any more" % (t0, t1))
        return found

    def info(self):
        with self._cv:
            shots = list(self._shots)
        return {"history_s": self.seconds, "fps": self.fps, "photos": len(shots),
                "mb": round(sum(len(s.jpeg) for s in shots) / 1e6, 1),
                "oldest": shots[0].t if shots else None, "newest": shots[-1].t if shots else None}


class Recording(object):
    """What every camera class gets: ``record`` / ``record_stop`` /
    ``history``."""

    history = None              # the History while recording, else None
    _record_thread = None
    _record_end = None

    def record(self, history_s, fps):
        """Keep the last ``history_s`` seconds of photos, ``fps`` a
        second. Already recording: the new values apply."""
        history = History(history_s, fps)
        self.record_stop()
        self._record_end = threading.Event()
        self.history = history
        self._record_thread = threading.Thread(
            target=self._record_loop, args=(history, self._record_end),
            daemon=True, name="camera-history-%s" % self.serial_number)
        self._record_thread.start()

    def record_stop(self):
        t, self._record_thread = self._record_thread, None
        if t is not None:
            self._record_end.set()
            t.join(timeout=15)
        self.history = None

    def _taken_at(self, shot):
        """When the ``get_all`` answer ``shot`` was taken, time.time()."""
        return shot[8]

    def _record_loop(self, history, end):
        """Take a photo ``fps`` times a second — or as often as the camera
        can, when that is less. While the camera is down nothing is taken:
        bringing it back is its recovery's."""
        next_at = time.monotonic()
        while not end.wait(max(0.0, next_at - time.monotonic())):
            next_at = max(next_at + 1.0 / history.fps, time.monotonic())
            if self.state != "ok":
                next_at = time.monotonic() + 0.5
                continue
            try:
                shot = self.get_all()
                img, t = shot[5], self._taken_at(shot)
                if img is None:
                    raise RuntimeError("the camera runs without its color channel")
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if not ok:
                    raise RuntimeError("jpeg encode failed")
                history.add(Shot(t, buf.tobytes(), img.shape[1], img.shape[0]))
            except Exception as ex:
                print("[camera %s] history: no photo — %s" % (self.serial_number, ex), flush=True)
                next_at = time.monotonic() + 1.0
