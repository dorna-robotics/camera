"""Hikrobot GigE (PoE) driver — the platform's third camera type.

Duck-types the same surface :class:`camera.Camera` (RealSense D405) and
:class:`camera.UEyeXS` expose, so ``CameraPool`` / ``MQTTDeviceAdapter``
/ ``Detection`` treat all three alike:

  Device protocol   id / state / msg / on_state_change /
                    on_hardware_available / recover / release
  Capture           connect / get_all / frame-shaped 9-tuple / close
  Intrinsics        camera_matrix / dist_coeffs / get_K / get_D

Differences from the D405, stated instead of papered over:

- **Color only.** No depth, no IR — ``get_all`` returns ``None`` in the
  depth/ir slots (the 9-tuple shape is preserved, same as a D405 with
  those channels unsubscribed). Depth-dependent calls (``xyz``) fail
  loudly downstream.
- **Network camera.** Connects over GigE Vision (PoE) — address it by
  ``ip=`` (e.g. "10.0.1.50") or ``serial_number=``. Enumeration is a
  UDP broadcast discovery on the local segment; a device that is
  streaming still answers discovery, so the presence monitor works
  while we hold the camera open (unlike the uEye daemon quirk).
- **Addressing is self-healing.** Discovery finds a camera on any
  subnet, opening needs one this host can route to. A camera stranded
  on 169.254.x (DHCP unanswered at boot — PoE brings the camera up
  before the router) is Force-IP'd to the ``ip=`` the caller gave, or
  to any free address on the host's subnet when none was given, then
  rebooted so it asks DHCP again now that the router is up, and opened
  on the lease it gets (the router's reservation). Nothing is written
  to the camera — keep cameras factory-default and put the address in
  the router, not the camera. Every step of the rescue goes to the
  journal (``camera.HikRobot: …``); measured on an MV-CU060 from a
  simulated power-on state: ~16 s, back on its reservation. When it
  cannot hand the camera back (the reset refused, or DHCP silent again)
  the camera still works on the temporary address and says so — its
  state message and ``address_note`` name the address and why.
- **Intrinsics are authored or nominal.** A C-mount body takes an
  interchangeable lens, so there is no meaningful factory pinhole to
  ship as a default. Author ``K``/``D``/``native_res`` in ``camera_cfg``
  for metric work; without them a PLACEHOLDER pinhole (focal = image
  width ≈ 53° HFOV, centered principal point, zero distortion) is
  reported and labeled ``"nominal"`` — good enough for drawing, not for
  measuring.
- **Exposure / gain are real knobs.** Unlike the uEye XS, the sensor is
  fully controllable: ``exposure`` in µs pins ExposureAuto=Off +
  ExposureTime (same unit the D405 uses); ``exposure=None`` leaves the
  camera in continuous auto. ``gain`` (dB) works the same way. Both
  are live too: ``set_exposure`` / ``auto_exposure`` / ``get_exposure``
  and ``set_gain`` / ``auto_gain`` / ``get_gain``.
- **White balance.** ``{"auto": True}`` continuous, ``{"once": True}``
  converge then hold, ``{"hold": True}`` freeze the current ratios,
  ``{"ratios": {"red": r, "green": g, "blue": b}}`` pin them (BalanceRatio,
  1024 = unity — what ``white_balance_info`` reads back, so a measured
  balance is written as numbers, not re-converged).
- **On demand by default.** ``acquisition="trigger"``: the camera is
  armed and silent; every grab software-triggers ONE frame, exposed at
  that moment, and the link carries nothing in between — so any number
  of cameras share a NIC and every capture is fresh. Auto exposure/WB
  get a warm-up burst at connect. ``acquisition="continuous"`` is the
  free-run stream: unpaced, ONE MV-CU060 fills a gigabit link (951
  Mbps) and the Pi 5 NIC drops frames — pair it with ``bandwidth=``
  (Mbps), which paces the stream (two cameras share fine at 300–400
  each).
- **Dead streams heal.** A grab that brings nothing while the SDK's
  receive counter stays flat (a link flap made the camera drop its
  session) rebuilds the session on that same capture. ``net_stats()``
  reports received/lost frames and packets.
- **An open camera is judged by its own session, never by a probe.**
  It is ``down`` only when it cannot deliver a frame AND its session
  cannot be rebuilt. Two authorities, one heal (``_heal``: rebuild when
  the camera answers, else down): the SDK's session-lost event (its
  control-channel heartbeat, ``MV_EXCEPTION_DEV_DISCONNECT``) between
  grabs, and a grab that cannot be served. Broadcast discovery and ping
  are probes of the NETWORK — on a streaming link their replies are lost
  with the camera fine (measured false downs 2026-11-24 / 11-30) — so
  they only answer, while down, "is the lost camera back?": then
  ``on_hardware_available`` fires (cooldown 10 s) and the pool's
  AutoRecover reconnects without user action. Every heal is logged and
  counted (``heals``, ``last_heal``), and so is every served capture
  that lost packets: a camera that needs them has a cable, a switch
  port or a PoE budget to look at.

The MVS runtime (``MvCameraControl`` Python bindings, installed by
Hikrobot's MVS package under ``/opt/MVS``) is only required to USE this
class — importing the module without it works, enumeration returns [],
and connect() raises with an actionable message.
"""

import os
import sys
import ctypes
import threading
import time

import numpy as np

from .camera import Helper
from .history import Recording


def _mvimport_paths():
    """Where Hikrobot's ``MvImport`` Python bindings may live.

    MVS does not pip-install its Python API — it drops a folder of
    ctypes wrappers (``MvImport/`` with ``MvCameraControl_class.py``)
    inside its install tree, and every app is expected to put that
    folder on ``sys.path`` itself. Search order, most deliberate first:

      1. ``<repo>/mvs/MvImport`` — a copy vendored into this repo
         (same standalone pattern as the IDS debs in ``ids/``; see
         ``mvs/README.md``). Copy the folder from any MVS install and
         the platform needs no path guessing at all.
      2. ``MVCAM_SDK_PATH`` — the env var the Linux MVS installer
         sets (=/opt/MVS); both the Linux and Windows tree layouts
         are probed under it in case it was set by hand.
      3. Default install trees for the current OS: ``/opt/MVS`` on
         Linux (Pi), ``Program Files[ (x86)]\\MVS`` on Windows.

    Only the *bindings* are located here. The MVS runtime library they
    wrap (``libMvCameraControl.so`` / ``MvCameraControl.dll``) must be
    installed on the machine either way — the bindings are wrappers,
    not the driver."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    cands = [os.path.join(repo, "mvs", "MvImport")]

    sdk = os.environ.get("MVCAM_SDK_PATH")
    if sdk:
        cands += [
            os.path.join(sdk, "Samples", "64", "Python", "MvImport"),
            os.path.join(sdk, "Samples", "aarch64", "Python", "MvImport"),
            os.path.join(sdk, "Development", "Samples", "Python", "MvImport"),
        ]

    if os.name == "nt":
        for pf in (os.environ.get("ProgramFiles(x86)"),
                   os.environ.get("ProgramFiles")):
            if pf:
                cands.append(os.path.join(
                    pf, "MVS", "Development", "Samples", "Python", "MvImport"))
    else:
        cands += [
            "/opt/MVS/Samples/64/Python/MvImport",        # x86_64 Linux
            "/opt/MVS/Samples/aarch64/Python/MvImport",   # Pi / arm64
            "/opt/MVS/Samples/Python/MvImport",           # older layouts
        ]
    return cands


def _win_register_runtime_dirs():
    """Windows: make sure the MVS runtime DLL is findable even when this
    process was launched BEFORE MVS was installed (its PATH predates the
    installer's edit — a very common Jupyter/VS Code situation; a kernel
    restart doesn't help because the kernel inherits the stale env from
    its parent). Probe the env var and the default install locations and
    register whichever exists, both ways: os.add_dll_directory (the
    Python 3.8+ mechanism) and a PATH prepend (dependent DLLs)."""
    if os.name != "nt":
        return
    cands = []
    env = os.environ.get("MVCAM_COMMON_RUNENV")
    if env:
        cands.append(os.path.join(env, "Win64_x64"))
    for cf in (os.environ.get("CommonProgramFiles(x86)"),
               os.environ.get("CommonProgramFiles")):
        if cf:
            cands.append(os.path.join(cf, "MVS", "Runtime", "Win64_x64"))
    for d in cands:
        if os.path.isfile(os.path.join(d, "MvCameraControl.dll")):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def _posix_register_runtime_dirs():
    """Make the runtime findable in a process that never sourced a login
    shell — a systemd service, cron, a Jupyter kernel launched from a
    desktop session.

    THE LINUX MVS INSTALLER EXPORTS ITS ENV FROM /etc/profile, which
    only LOGIN shells read. The vendored bindings build their library
    path as::

        os.getenv("MVCAM_COMMON_RUNENV") + "/aarch64/libMvCameraControl.so"

    so with the variable unset that is ``None + str`` -> TypeError, the
    import fails, and enumeration returns [] on a machine where the SDK
    is installed and the camera is pingable. Measured on a vision Pi:
    a login shell sees /opt/MVS/lib, a service context sees nothing —
    which is the difference between the notebook working and the daemon
    finding no cameras at all.

    This is the POSIX twin of _win_register_runtime_dirs. It only ever
    FILLS IN a missing value, so an explicit environment still wins.
    """
    if os.name == "nt" or os.environ.get("MVCAM_COMMON_RUNENV"):
        return
    for root in ("/opt/MVS",):
        lib = os.path.join(root, "lib")
        if os.path.isdir(lib):
            os.environ["MVCAM_COMMON_RUNENV"] = lib
            os.environ.setdefault("MVCAM_SDK_PATH", root)
            return


# Import the bindings: plain import first (already on PYTHONPATH or
# vendored next to the caller), then extend sys.path with the known
# locations and retry. Failure leaves _mv=None — the module stays
# importable, enumeration returns [], connect() raises actionably.
_win_register_runtime_dirs()
_posix_register_runtime_dirs()
try:
    import MvCameraControl_class as _mv
    _MVS_ERR = None
except Exception:
    for _p in _mvimport_paths():
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.append(_p)
    try:
        import MvCameraControl_class as _mv
        _MVS_ERR = None
    except Exception as _ex:      # ImportError or missing runtime library
        _mv = None
        _MVS_ERR = str(_ex)


_SDK_WARNED = False


def _warn_sdk_missing():
    """Say once why there is no SDK. Once, not every call: enumeration
    runs in polling loops."""
    global _SDK_WARNED
    if _SDK_WARNED:
        return
    _SDK_WARNED = True
    sys.stderr.write(
        "camera.HikRobot: MVS runtime not loaded, so no GigE camera can be "
        "found (this is NOT a cabling or network problem).\n"
        f"  reason: {_MVS_ERR}\n"
        "  fix:    install the vendored runtime — see mvs/README.md\n"
        "          (a Jupyter kernel started before the install must be "
        "restarted)\n"
    )


_MV_INIT_LOCK = threading.Lock()
_MV_INITED = False


def _mv_ensure_init():
    """One-time SDK init (newer MVS releases require MV_CC_Initialize;
    older ones don't have it — both handled)."""
    global _MV_INITED
    if _mv is None or _MV_INITED:
        return
    with _MV_INIT_LOCK:
        if _MV_INITED:
            return
        try:
            if hasattr(_mv.MvCamera, "MV_CC_Initialize"):
                _mv.MvCamera.MV_CC_Initialize()
        except Exception:
            pass
        _MV_INITED = True


def _ip_to_str(n):
    """GigE discovery reports the IP as a host-order uint32 with the
    first octet in the top byte (the MVS samples decode it this way)."""
    return ".".join(str((int(n) >> s) & 0xFF) for s in (24, 16, 8, 0))


def _ip_to_int(ip_str):
    a, b, c, d = (int(x) for x in str(ip_str).split("."))
    return (a << 24) | (b << 16) | (c << 8) | d


def _local_ip_for(dst_ip):
    """The local NIC address the OS would route to ``dst_ip`` from —
    the connect() trick sends no traffic, it only resolves the route."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((dst_ip, 1))
        return s.getsockname()[0]
    finally:
        s.close()


def _nic_mask_for(nic_ip):
    """Netmask (host-order int) of the local NIC holding ``nic_ip``, read
    from the OS (Linux ``ip -o -4 addr``). /24 when it cannot be read —
    right for every bench and PoE segment seen so far, and the only
    thing it feeds is a same-subnet test plus a volatile Force-IP."""
    import re
    import subprocess
    try:
        out = subprocess.run(["ip", "-o", "-4", "addr", "show"],
                             capture_output=True, text=True,
                             timeout=3).stdout
        for m in re.finditer(r"inet (\d+\.\d+\.\d+\.\d+)/(\d+)", out):
            if m.group(1) == nic_ip:
                plen = int(m.group(2))
                return (0xFFFFFFFF << (32 - plen)) & 0xFFFFFFFF
    except Exception:
        pass
    return 0xFFFFFF00


def _scpd_for(mbps, pkt_bytes, tick_hz, link_mbps=1000):
    """GevSCPD ticks that pace one camera's stream to ``mbps``.

    A GigE camera bursts every frame at line rate no matter how low the
    fps; the inter-packet delay is the only knob that lowers the PEAK.
    Per packet: it occupies ``pkt+38`` bytes of wire at link speed, and
    we want one packet per ``pkt*8/mbps`` seconds — the gap between the
    two, in camera timestamp ticks, is the delay. Measured on a
    MV-CU060-10GC (100 MHz tick, 1500 B packets): 300 Mbps -> 2770 ticks
    -> 6.5 fps and a 686 Mbps link with two cameras, zero loss."""
    if not mbps or mbps <= 0:
        return 0
    wire = (pkt_bytes + 38) * 8.0 / (link_mbps * 1e6)
    period = pkt_bytes * 8.0 / (mbps * 1e6)
    return max(0, int(round((period - wire) * tick_hz)))


def _log(msg):
    """One line to stderr — the vision unit's journal. For events an
    operator or a maintainer must be able to find afterwards (a session
    rebuilt, packets lost): rare by construction, never per frame."""
    sys.stderr.write(f"camera.HikRobot: {msg}\n")
    sys.stderr.flush()


# The MVS SDK is not thread-safe across enumerate / create / open: the
# device list it hands back lives in shared library memory, and a
# concurrent MV_CC_EnumDevices (every live camera's presence watcher
# fires one every 3 s) corrupts a CreateHandle/OpenDevice happening on
# another thread — measured 2026-09-07: with one camera live, rescuing a
# second failed every OpenDevice. Serialize all three through one gate,
# held only around the C-calls, never across a sleep or a callback.
_SDK_GATE = threading.RLock()
# The SDK's exception callback: void (*)(unsigned int msg_type, void *user).
# MV_EXCEPTION_DEV_DISCONNECT = 0x00008001 (CameraParams_const).
_EXC_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_uint, ctypes.c_void_p)
_DEV_DISCONNECT = 0x00008001


def _ping(ip, timeout_s=1):
    """One ICMP ping, cross-platform, quiet. Used as the presence probe
    for cross-subnet cameras that broadcast discovery cannot see."""
    import subprocess
    if os.name == "nt":
        cmd = ["ping", "-n", "1", "-w", str(int(timeout_s * 1000)), ip]
    else:
        cmd = ["ping", "-c", "1", "-W", str(int(timeout_s)), ip]
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              timeout=timeout_s + 2).returncode == 0
    except Exception:
        return False


def _cstr(buf):
    """NUL-terminated ctypes char/ubyte array -> str."""
    return bytes(bytearray(buf)).partition(b"\0")[0].decode(errors="replace")


_ERR_NAMES = None


def _err(ret):
    """Human-readable MVS error: 'MV_E_UDP_RECV_DATA (0x80000214)'
    instead of a bare hex code — the names come from the vendored
    MvErrorDefine constants."""
    global _ERR_NAMES
    code = ret & 0xFFFFFFFF
    if _ERR_NAMES is None and _mv is not None:
        try:
            _ERR_NAMES = {v & 0xFFFFFFFF: k for k, v in vars(_mv).items()
                          if k.startswith("MV_E_") and isinstance(v, int)}
        except Exception:
            _ERR_NAMES = {}
    name = (_ERR_NAMES or {}).get(code)
    return f"{name} (0x{code:08x})" if name else f"0x{code:08x}"


class _HikIntrinsics(object):
    """rs.intrinsics-shaped shim (fx/fy/ppx/ppy/coeffs + width/height) so
    Helper.pixel()/xyz math and camera_matrix() work unchanged."""

    def __init__(self, width, height, fx, fy, ppx, ppy, coeffs=None):
        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx)
        self.fy = float(fy)
        self.ppx = float(ppx)
        self.ppy = float(ppy)
        self.coeffs = [float(v) for v in (coeffs if coeffs is not None else [0.0] * 5)]


class HikRobot(Recording, Helper):
    # Inherits Helper's pure projection math (pixel/xyz_estimate) — the
    # same surface Detection calls on the D405 class. Helper.xyz needs
    # depth and honestly fails on this color-only device.

    camera_type = "hikrobot"

    def __init__(self):
        super().__init__()
        self.serial_number = None
        self.ip = None
        self.state = "down"
        self.msg = "not connected"
        self._listeners = []
        self._available_listeners = []
        self._listeners_lock = threading.Lock()

        self._cam = None               # MvCamera handle, None when closed
        self._buf = None               # reusable BGR grab buffer
        self._sdk_lock = threading.Lock()
        self._connect_kwargs = {}
        self._recover_lock = threading.Lock()
        self._cross_subnet = False     # opened by IP across a router?
        self._stalls = 0               # consecutive no-frame grabs
        self._acquisition = "trigger"  # see connect()

        self.width = 0
        self.height = 0
        self.intr = None               # authored K/D shim, else None
        self.intr_source = "nominal"
        self.mode = "bgr"
        self.stream = None             # {"width","height","fps"} actual
        self.stream_actual = None
        self.filter = {}
        # Color-only device — camera_list reports this so channel pickers
        # (playground Source) offer exactly what the camera has.
        self._enabled_channels = {"color"}

        self.exposure_auto = True
        self.gain_auto = True
        self.wb_cfg = {"auto": True}

        # session watcher (see _watch_start): the SDK's session-lost
        # event, and the return of a lost camera
        self._watch_stop = threading.Event()
        self._watch_thread = None
        self._session_lost = threading.Event()   # set by the SDK's exception callback
        self._exc_cb = None                       # the ctypes callback — held, or the SDK calls freed memory
        self.heals = 0                            # sessions rebuilt since this object was made (_heal)
        self.address_note = None                  # why the camera is on a temporary address, or None
        self.last_heal = None                     # {"at", "reason", "rebuilt", "s"} of the latest

    # ── Device protocol (mirrors camera.Camera) ──────────────────────

    @property
    def id(self):
        return self.serial_number

    def on_state_change(self, callback):
        with self._listeners_lock:
            self._listeners.append(callback)

    def on_hardware_available(self, callback):
        with self._listeners_lock:
            self._available_listeners.append(callback)

    def _set_state(self, new_state, msg=""):
        new_msg = str(msg or "")
        if self.state == new_state and self.msg == new_msg:
            return
        self.state = new_state
        self.msg = new_msg
        with self._listeners_lock:
            cbs = list(self._listeners)
        for cb in cbs:
            try:
                cb(new_state, self.msg)
            except Exception:
                pass

    def release(self):
        return self.close()

    # ── Enumeration ──────────────────────────────────────────────────

    @staticmethod
    def _enum_raw():
        """[(MV_CC_DEVICE_INFO struct, info dict)] for attached GigE
        devices. The struct is what MV_CC_CreateHandle needs; the dict is
        what callers see. Empty when the SDK is absent."""
        if _mv is None:
            return []
        _mv_ensure_init()
        try:
            with _SDK_GATE:
                dl = _mv.MV_CC_DEVICE_INFO_LIST()
                if _mv.MvCamera.MV_CC_EnumDevices(_mv.MV_GIGE_DEVICE, dl) != 0:
                    return []
                out = HikRobot._enum_copy(dl)
            return out
        except Exception:
            return []

    @staticmethod
    def _enum_copy(dl):
        """Copy the SDK's device list into our own structs. Call under
        _SDK_GATE while ``dl`` is fresh: ``.contents`` is a view into
        memory the SDK owns and rewrites on the next EnumDevices (every
        3 s from every live camera's presence watcher), so the struct a
        caller keeps for CreateHandle MUST be a copy — otherwise the
        list re-ordering silently turns "camera A's struct" into camera
        B's, and a Force-IP meant for A moves B (measured 2026-09-07)."""
        out = []
        for i in range(int(dl.nDeviceNum)):
            src = ctypes.cast(dl.pDeviceInfo[i],
                              ctypes.POINTER(_mv.MV_CC_DEVICE_INFO)).contents
            st = _mv.MV_CC_DEVICE_INFO()
            ctypes.memmove(ctypes.byref(st), ctypes.byref(src),
                           ctypes.sizeof(st))
            gige = st.SpecialInfo.stGigEInfo
            out.append((st, {
                "serial_number": _cstr(gige.chSerialNumber),
                "name": _cstr(gige.chModelName),
                "user_name": _cstr(gige.chUserDefinedName),
                "ip": _ip_to_str(gige.nCurrentIp),
                "camera_type": "hikrobot",
            }))
        return out

    @staticmethod
    def all_device():
        """Attached Hikrobot GigE devices: [{serial_number, name,
        user_name, ip, camera_type}]. Empty when the SDK is absent —
        and it SAYS SO, once, rather than looking like "no cameras
        attached". The two are indistinguishable to the caller and lead
        to completely different fixes: install the runtime, versus check
        the cable. Measured cost of not saying it: a bench session spent
        on a camera that pinged fine the whole time."""
        if _mv is None:
            _warn_sdk_missing()
        return [d for _, d in HikRobot._enum_raw()]

    # ── Connect / close ──────────────────────────────────────────────

    def connect(
        self,
        serial_number="",
        ip="",                # GigE address, e.g. "10.0.1.50" — either key selects
        stream=None,          # {"width","height","fps"} — best-effort ROI/fps, actuals read back
        K=None,
        D=None,
        native_res=None,
        exposure=None,        # µs (same unit as the D405); None = continuous auto
        gain=None,            # dB; None = continuous auto
        wb=None,              # {"auto": True} | {"once": True} | {"hold": True}
        packet_delay=None,    # GevSCPD ticks — paces the stream's packet
                              # bursts for links that can't absorb line-rate
                              # (Wi-Fi bench: ~8000). None = no pacing (wired).
        bandwidth=None,       # Mbps — the same pacing, stated as a link
                              # share: SCPD is computed from the camera's
                              # tick rate + packet size at open. Several
                              # cameras on one NIC MUST share the link:
                              # two MV-CU060 unpaced = 975 Mbps and the
                              # Pi 5 NIC drops frames. packet_delay wins
                              # when both are given. None = no pacing.
        binning=None,         # 2 or 4 — on-sensor pixel binning: full FOV at
                              # 1/4 (or 1/16) the data per frame. THE fix for
                              # lossy links; also brightens (averaged pixels).
        acquisition="trigger",  # "trigger": armed and silent, each grab
                              # software-triggers ONE fresh frame — the
                              # link is idle between captures, so any
                              # number of cameras share a NIC. "continuous":
                              # free-run at max fps (pair with bandwidth=).
        mode="bgr",
        filter={},
        max_tries=3,
        raise_on_fail=False,
        **_ignored,           # tolerate D405-only keys (channels, ...)
    ):
        if _mv is None:
            where = (r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"
                     if os.name == "nt" else
                     "/opt/MVS/Samples/64/Python/MvImport")
            msg = ("Hikrobot MVS runtime not available (%s) — install MVS "
                   "from hikrobotics.com (it ships the Python bindings under "
                   "%s), then restart this process/kernel. Alternatively "
                   "vendor the MvImport folder into <repo>/mvs/MvImport — "
                   "see mvs/README.md" % (_MVS_ERR, where))
            self._set_state("down", msg)
            if raise_on_fail:
                raise RuntimeError(msg)
            return False

        self.address_note = None      # set by the rescue when it ends on a temporary address
        self._connect_kwargs = dict(
            serial_number=serial_number, ip=ip, stream=stream, K=K, D=D,
            native_res=native_res, exposure=exposure, gain=gain, wb=wb,
            packet_delay=packet_delay, bandwidth=bandwidth, binning=binning,
            acquisition=acquisition,
            mode=mode, filter=filter, max_tries=max_tries,
        )
        self._packet_delay = packet_delay
        self._bandwidth = bandwidth
        self._acquisition = "continuous" if acquisition == "continuous" else "trigger"
        self._binning = binning
        self.filter = filter
        self.mode = mode

        devs = self._enum_raw()
        match = None
        if serial_number:
            match = [(s, d) for s, d in devs
                     if d["serial_number"] == str(serial_number)]
        elif ip:
            match = [(s, d) for s, d in devs if d["ip"] == str(ip)]
        else:
            match = devs

        self._cross_subnet = False
        if match:
            dev_struct, dev = match[0]
            try:
                dev_struct, dev = self._ensure_routable(dev_struct, dev, ip)
            except Exception as ex:
                msg = f"Hikrobot connect failed: {ex}"
                self._set_state("down", msg)
                if raise_on_fail:
                    raise RuntimeError(msg)
                return False
            self.serial_number = dev["serial_number"]
            self.ip = dev["ip"]
        elif ip and _ping(str(ip)):
            # Cross-subnet fallback: broadcast discovery is subnet-local,
            # but the camera is routable (ping answers) — e.g. host on
            # 10.0.3.x, camera on 10.0.1.x behind a router. Build the
            # GigE device descriptor by hand and open unicast. The serial
            # is read from the device after open. Presence monitoring
            # switches to ICMP ping (discovery can't see the device).
            # NOTE: routed paths (especially Wi-Fi) drop UDP stream
            # packets — fine for bench tests, use a same-subnet NIC for
            # production streaming.
            dev_struct = self._device_info_for_ip(str(ip))
            dev = None
            self.serial_number = None       # filled after open
            self.ip = str(ip)
            self._cross_subnet = True
        else:
            what = (f"serial={serial_number}" if serial_number
                    else f"ip={ip}" if ip else "any")
            msg = (f"Hikrobot device not found ({what}) — not in broadcast "
                   f"discovery and not answering ping. Check PoE link/power "
                   f"and that the camera is reachable from this host")
            self._set_state("down", msg)
            if raise_on_fail:
                raise RuntimeError(msg)
            return False

        last_ex = None
        for attempt in range(max_tries):
            try:
                self._open(dev_struct, stream, K, D, native_res,
                           exposure, gain, wb)
                # cross-subnet open: discovery gave us no serial — read
                # it from the device so id/presence tracking work.
                if not self.serial_number:
                    try:
                        self.serial_number = self._read_string("DeviceSerialNumber")
                    except Exception:
                        self.serial_number = self.ip   # last-resort stable id
                # end-to-end verification — one real frame. A camera
                # the rescue left on a temporary address works — the
                # card says where it is and why (address_note).
                self._grab_bgr()
                self._set_state("ok", self.address_note or "")
                self._watch_start()
                return True
            except Exception as ex:
                last_ex = ex
                self._close_handle_quiet()
                # Backoff past the camera's control-session heartbeat
                # timeout (~3 s): after an abnormal close (lossy-link
                # latch) the camera refuses a new exclusive open until
                # the stale session expires — quick retries all land
                # inside that window and fail with MV_E_UDP_RECV_DATA.
                time.sleep(1.0 + 1.5 * attempt)
        msg = f"Hikrobot connect failed: {last_ex}"
        self._set_state("down", msg)
        if raise_on_fail:
            raise RuntimeError(msg)
        return False

    # feature-access helpers (handle the MVS get-struct dance once)

    def _get_int(self, key):
        v = _mv.MVCC_INTVALUE()
        ctypes.memset(ctypes.byref(v), 0, ctypes.sizeof(v))
        if self._cam.MV_CC_GetIntValue(key, v) != 0:
            raise RuntimeError(f"GetIntValue({key}) failed")
        return int(v.nCurValue)

    def _get_float(self, key):
        v = _mv.MVCC_FLOATVALUE()
        ctypes.memset(ctypes.byref(v), 0, ctypes.sizeof(v))
        if self._cam.MV_CC_GetFloatValue(key, v) != 0:
            raise RuntimeError(f"GetFloatValue({key}) failed")
        return float(v.fCurValue)

    def _check_range(self, key, value):
        """Raise before any write when ``value`` is outside the camera's
        own range for float node ``key`` — a refused value must not leave
        a half-applied setting (auto already switched off, value not set:
        measured on an MV-CU060's Gain)."""
        v = _mv.MVCC_FLOATVALUE()
        ctypes.memset(ctypes.byref(v), 0, ctypes.sizeof(v))
        if self._cam.MV_CC_GetFloatValue(key, v) != 0:
            raise RuntimeError(f"GetFloatValue({key}) failed")
        if not (v.fMin <= float(value) <= v.fMax):
            raise ValueError(f"{key} {value} is outside this camera's range "
                             f"{v.fMin:g}..{v.fMax:g}")

    def _get_enum(self, key):
        v = _mv.MVCC_ENUMVALUE()
        ctypes.memset(ctypes.byref(v), 0, ctypes.sizeof(v))
        if self._cam.MV_CC_GetEnumValue(key, v) != 0:
            raise RuntimeError(f"GetEnumValue({key}) failed")
        return int(v.nCurValue)

    def _has_enum(self, key):
        """True when the camera has the enum node ``key``."""
        v = _mv.MVCC_ENUMVALUE()
        ctypes.memset(ctypes.byref(v), 0, ctypes.sizeof(v))
        return self._cam.MV_CC_GetEnumValue(key, v) == 0

    def _read_string(self, key):
        v = _mv.MVCC_STRINGVALUE()
        ctypes.memset(ctypes.byref(v), 0, ctypes.sizeof(v))
        if self._cam.MV_CC_GetStringValue(key, v) != 0:
            raise RuntimeError(f"GetStringValue({key}) failed")
        return _cstr(v.chCurValue)

    @staticmethod
    def _device_info_for_ip(ip_str):
        """Hand-built GigE device descriptor for a camera broadcast
        discovery cannot see (different subnet, routed path). nNetExport
        tells the SDK which local NIC to bind — resolved from the OS
        routing table."""
        st = _mv.MV_CC_DEVICE_INFO()
        ctypes.memset(ctypes.byref(st), 0, ctypes.sizeof(st))
        st.nTLayerType = _mv.MV_GIGE_DEVICE
        st.SpecialInfo.stGigEInfo.nCurrentIp = _ip_to_int(ip_str)
        try:
            st.SpecialInfo.stGigEInfo.nNetExport = _ip_to_int(_local_ip_for(ip_str))
        except Exception:
            pass
        return st

    def _ensure_routable(self, dev_struct, dev, want_ip):
        """Make a discovered camera openable — returns the (struct, dict)
        to open, unchanged when it already is.

        Discovery is a broadcast, so it finds a camera on ANY subnet;
        OpenDevice is unicast and needs an address this host can route
        to. A factory-default camera whose DHCP request went unanswered
        (the PoE switch powers it seconds after mains, the router takes
        a minute to boot) sits on 169.254.x.x: discovered, unopenable,
        and the SDK reports that as MV_E_UDP_RECV_DATA — the same code
        as "another host holds it". Measured cost of not handling it: a
        bench session chasing a phantom second host.

        So: camera off this NIC's subnet -> Force-IP it to the address
        the caller asked for, then re-discover it there. Force-IP is
        VOLATILE on purpose: the next power cycle gives DHCP another
        chance, so a router reservation still wins whenever it works
        (and the camera shows up in the router's client list); this is
        the safety net, not the addressing plan."""
        g = dev_struct.SpecialInfo.stGigEInfo
        nic_ip, cam_ip = int(g.nNetExport), int(g.nCurrentIp)
        if not nic_ip:
            return dev_struct, dev
        mask = _nic_mask_for(_ip_to_str(nic_ip))
        if (cam_ip & mask) == (nic_ip & mask):
            return dev_struct, dev
        sn = dev["serial_number"]
        subnet = f"{_ip_to_str(nic_ip & mask)}/{_ip_to_str(mask)}"
        _log(f"camera {sn}: found at {dev['ip']}, off this host's subnet {subnet} — "
             f"its DHCP request went unanswered at power-on (the PoE switch up "
             f"before the router?); moving it on a temporary address, then "
             f"resetting it to ask DHCP again")
        if not want_ip:
            # No address in the config (the GUI's Add sends only the
            # serial): any FREE address on this subnet will do — it is a
            # stepping stone. We only need to reach the camera long
            # enough to reboot it; it then asks DHCP and lands on the
            # router's reservation, and we open it there.
            want_ip = self._free_address(nic_ip, mask)
            if not want_ip:
                raise RuntimeError(
                    f"camera {sn} is at {dev['ip']}, not on this host's "
                    f"subnet ({subnet}), and no free address was found "
                    f"there to move it to")
        want_ip = str(want_ip)
        if (_ip_to_int(want_ip) & mask) != (nic_ip & mask):
            raise RuntimeError(
                f"camera {sn} is at {dev['ip']} and the requested ip="
                f"{want_ip} is not on this host's subnet ({subnet}) either")
        if _ping(want_ip):
            raise RuntimeError(
                f"camera {sn} is at {dev['ip']} (unreachable) and {want_ip} "
                f"already answers — another device holds that address")
        dev_struct, dev = self._force_ip(dev_struct, dev, want_ip, mask)
        return self._reboot_for_dhcp(dev_struct, dev, want_ip, mask, nic_ip)

    def _free_address(self, nic_ip, mask):
        """A host address on the NIC's subnet nothing answers on: not
        the NIC, not the gateway-ish .1, not another discovered camera,
        and no ping reply. Scanned from the top of the range down, where
        reservations rarely live. None when the subnet is full."""
        net = nic_ip & mask
        size = (~mask) & 0xFFFFFFFF
        taken = {nic_ip, net | 1} | {
            _ip_to_int(d["ip"]) for _, d in self._enum_raw()}
        for host in range(min(size - 1, 250), 1, -1):
            cand = net | host
            if cand in taken:
                continue
            ip = _ip_to_str(cand)
            if not _ping(ip):
                return ip
        return None

    def _find(self, sn):
        """(struct, dict) for serial ``sn`` in discovery right now, or None."""
        for s, d in self._enum_raw():
            if d["serial_number"] == sn:
                return s, d
        return None

    def _force_ip(self, dev_struct, dev, want_ip, mask):
        """GigE Force-IP (volatile) to ``want_ip``, then re-discover the
        camera there — the SDK needs a struct that carries the NEW
        address to open it."""
        with _SDK_GATE:
            cam = _mv.MvCamera()
            try:
                ret = cam.MV_CC_CreateHandle(dev_struct)
                if ret == 0:
                    ret = cam.MV_GIGE_ForceIpEx(_ip_to_int(want_ip), mask, 0)
            finally:
                try:
                    cam.MV_CC_DestroyHandle()
                except Exception:
                    pass
        _log(f"camera {dev['serial_number']}: Force-IP {dev['ip']} -> {want_ip} ({_err(ret)})")
        if ret != 0:
            raise RuntimeError(
                f"Force-IP {dev['ip']} -> {want_ip} failed ({_err(ret)})")
        sn = dev["serial_number"]
        deadline = time.time() + 12.0     # measured: 0.1 s; margin is cheap
        while time.time() < deadline:
            time.sleep(0.5)
            found = self._find(sn)
            if found and found[1]["ip"] == want_ip:
                return found
        raise RuntimeError(
            f"Force-IP {dev['ip']} -> {want_ip} accepted but camera {sn} "
            f"did not reappear there")

    def _reboot_for_dhcp(self, dev_struct, dev, want_ip, mask, nic_ip):
        """Hand a Force-IP'd camera back to the router.

        A camera rescued by Force-IP works, but holds no DHCP lease: the
        router never lists it and the reservation never applies until
        the next power cycle. The reason it was stranded — the router
        was still booting when the PoE switch powered the camera — has
        passed by the time anyone calls connect(), so reboot it now that
        we can talk to it: it asks DHCP again, gets its reserved
        address, and we open it there. Comes back on 169.254.x anyway
        (DHCP genuinely unanswered at this site)? Force-IP once more and
        proceed — no second reset, so this can never loop. Cost: ~15 s,
        only on the stranded path."""
        sn = dev["serial_number"]
        ok = False
        # A camera answers broadcast discovery on its new Force-IP
        # address before its unicast GVCP control channel is ready, so
        # the first OpenDevice here can miss with UDP_RECV_DATA. Give it
        # a short settle, then retry patiently — the reset is what puts
        # the camera back on DHCP, so it is worth ~20 s of trying.
        time.sleep(2.0)
        for attempt in range(8):
            with _SDK_GATE:
                cam = _mv.MvCamera()
                ropen = rreset = None
                try:
                    rc = cam.MV_CC_CreateHandle(dev_struct)
                    if rc == 0:
                        ropen = cam.MV_CC_OpenDevice(_mv.MV_ACCESS_Exclusive, 0)
                        if ropen == 0:
                            rreset = cam.MV_CC_SetCommandValue("DeviceReset")
                    ok = (ropen == 0 and rreset == 0)
                except Exception as ex:
                    _log(f"camera {sn}: reset attempt {attempt + 1}/8 raised {ex}")
                    ok = False
                finally:
                    for f in (cam.MV_CC_CloseDevice, cam.MV_CC_DestroyHandle):
                        try:
                            f()
                        except Exception:
                            pass
            _log(f"camera {sn}: reset attempt {attempt + 1}/8 at {want_ip} — "
                 f"{'sent' if ok else 'refused'} (open "
                 f"{_err(ropen) if ropen is not None else '-'}, reset "
                 f"{_err(rreset) if rreset is not None else '-'})")
            if ok:
                break
            time.sleep(2.0)
        if not ok:
            # The camera works on the forced address; it is not its own.
            self.address_note = (f"on temporary address {want_ip}: the reset that hands it "
                                 f"back to DHCP was refused 8 times — its router "
                                 f"reservation applies at its next power cycle")
            _log(f"camera {sn}: {self.address_note}")
            return dev_struct, dev
        # Discovery keeps answering for the old entry for a beat after
        # the reset — wait for the silence before waiting for the return.
        deadline = time.time() + 10.0
        while time.time() < deadline and self._find(sn):
            time.sleep(0.5)

        deadline = time.time() + 45.0
        found = None
        while time.time() < deadline and not found:
            time.sleep(0.5)
            found = self._find(sn)
        if not found:
            raise RuntimeError(
                f"camera {sn} rebooted (to re-acquire DHCP after Force-IP "
                f"{want_ip}) but did not come back — check PoE power")
        s, d = found
        cam_ip = int(s.SpecialInfo.stGigEInfo.nCurrentIp)
        if (cam_ip & mask) == (nic_ip & mask):
            _log(f"camera {sn}: back from its reset on its DHCP lease {d['ip']}")
            return s, d                     # real lease — router lists it
        self.address_note = (f"on temporary address {want_ip}: after its reset it asked "
                             f"DHCP again and got no answer ({d['ip']}) — check the "
                             f"router's DHCP; the reservation applies when it answers")
        _log(f"camera {sn}: {self.address_note}")
        return self._force_ip(s, d, want_ip, mask)

    def _present(self):
        """Is the camera visible right now? Broadcast discovery first,
        ICMP ping as the fallback — always, not just cross-subnet:
        discovery replies are broadcast UDP and get lost routinely on
        lossy links (Wi-Fi), so a discovery miss alone must never count
        as device-gone when a unicast ping still answers."""
        sn = self.serial_number
        if sn and any(d["serial_number"] == sn for d in self.all_device()):
            return True
        if self.ip:
            return _ping(self.ip)
        return False

    def _open(self, dev_struct, stream, K, D, native_res, exposure, gain, wb):
        cam = _mv.MvCamera()
        with _SDK_GATE:
            ret = cam.MV_CC_CreateHandle(dev_struct)
            if ret != 0:
                raise RuntimeError(f"MV_CC_CreateHandle failed ({_err(ret)})")
            self._cam = cam
            ret = cam.MV_CC_OpenDevice(_mv.MV_ACCESS_Exclusive, 0)
        if ret != 0:
            # exclusive GigE control — a second host/process cannot open
            # it, and the camera says so (ACCESS_DENIED). Anything else
            # is the control channel not answering: unreachable address,
            # or a stale session lease from an abnormal close (~3 s).
            denied = getattr(_mv, "MV_E_ACCESS_DENIED", 0x80000203)
            if (ret & 0xFFFFFFFF) == (denied & 0xFFFFFFFF):
                hint = "another process/host is holding the camera"
            else:
                hint = ("no reply on the control channel — camera "
                        "unreachable from this host, or a previous "
                        "session's lease has not expired yet")
            raise RuntimeError(
                f"MV_CC_OpenDevice failed ({_err(ret)}) — {hint}")

        # The SDK's own judgment of the session: its control-channel
        # heartbeat failing raises MV_EXCEPTION_DEV_DISCONNECT on an SDK
        # thread. The callback only flags it — no SDK call may run on
        # that thread; the watcher heals (_watch_start).
        self._session_lost.clear()
        self._exc_cb = _EXC_CB_TYPE(self._on_sdk_exception)
        ret = cam.MV_CC_RegisterExceptionCallBack(self._exc_cb, None)
        if ret != 0:
            raise RuntimeError(f"MV_CC_RegisterExceptionCallBack failed ({_err(ret)})")

        # GVCP robustness — must be set AFTER open (verified: pre-open
        # calls return OK but don't take effect). Retries keep one lost
        # control reply from escalating; per the SDK docs, "can avoid
        # dropping the camera". Harmless on clean wired links.
        try:
            cam.MV_GIGE_SetGvcpTimeout(300)
            cam.MV_GIGE_SetRetryGvcpTimes(10)
        except Exception:
            pass

        # GigE tuning: jumbo-aware packet size (big win on PoE links)
        try:
            psize = cam.MV_CC_GetOptimalPacketSize()
            if int(psize) > 0:
                cam.MV_CC_SetIntValue("GevSCPSPacketSize", int(psize))
        except Exception:
            pass

        # Inter-packet delay — pace stream bursts for links that can't
        # absorb gigabit line rate (each frame is BURST at line rate no
        # matter how low the fps; Wi-Fi/router buffers drop the tail of
        # the burst → the striped-image signature). Wired links: leave
        # None, pacing costs throughput.
        # NOTE: camera registers PERSIST across sessions — when the
        # option is not requested, actively restore the full-speed
        # default, or yesterday's Wi-Fi throttle silently survives into
        # today's wired session.
        scpd = getattr(self, "_packet_delay", None)
        if scpd is None and getattr(self, "_bandwidth", None):
            try:
                scpd = _scpd_for(float(self._bandwidth),
                                 self._get_int("GevSCPSPacketSize"),
                                 self._get_int("GevTimestampTickFrequency"))
            except Exception:
                scpd = None            # node missing: run unpaced, say so
        try:
            cam.MV_CC_SetIntValue("GevSCPD", int(scpd or 0))
        except Exception:
            pass
        self.packet_delay_actual = int(scpd or 0)

        # Packet resend — re-request lost stream packets instead of
        # discarding the whole frame. The difference between "mostly
        # dead" and "usable" on lossy links; harmless on clean wired
        # links (nothing to resend).
        try:
            cam.MV_GIGE_SetResend(1, 100, 50)
            cam.MV_GIGE_SetResendMaxRetryTimes(5)
        except Exception:
            pass

        # On-sensor binning — full FOV at a fraction of the wire data
        # (2 -> 1/4, 4 -> 1/16 bytes/frame). Set BEFORE Width/Height
        # are read back so stream_actual reports the binned geometry.
        # Registers persist across sessions: no binning requested means
        # binning must be explicitly reset to 1, then Width/Height
        # restored to the (now larger) sensor maximum.
        bin_val = int(getattr(self, "_binning", None) or 1)
        for key in ("BinningHorizontal", "BinningVertical"):
            try:
                cam.MV_CC_SetEnumValue(key, bin_val)
            except Exception:
                pass
        # NEVER SILENTLY RUN AT A GEOMETRY THE CALLER DID NOT ASK FOR.
        # A rejected binning leaves the register at whatever the LAST
        # session set, so asking for 4 on a sensor that tops out at 2
        # used to hand back a 2-binned image that looked perfectly
        # healthy — and every ROI authored against the expected geometry
        # silently addressed the wrong pixels. Resolution is a contract,
        # not a preference: fail loudly instead.
        if getattr(self, "_binning", None):
            actual_bin = []
            for key in ("BinningHorizontal", "BinningVertical"):
                try:
                    actual_bin.append(self._get_enum(key))
                except Exception:
                    actual_bin.append(None)
            if any(b != bin_val for b in actual_bin if b is not None):
                raise RuntimeError(
                    "binning=%d not applied by this sensor (it reports "
                    "H=%s V=%s). Pick a binning the camera supports — "
                    "running at a different geometry than requested would "
                    "silently move every ROI."
                    % (bin_val, actual_bin[0], actual_bin[1]))
        if not (stream and stream.get("width")):
            try:
                cam.MV_CC_SetIntValue("Width", self._get_int("WidthMax"))
                cam.MV_CC_SetIntValue("Height", self._get_int("HeightMax"))
            except Exception:
                pass

        # Acquisition: on demand (default) or free-run. Registers persist
        # across sessions, so BOTH branches set the mode explicitly.
        if self._acquisition == "continuous":
            cam.MV_CC_SetEnumValue("TriggerMode", _mv.MV_TRIGGER_MODE_OFF)
        else:
            for key, val in (("TriggerMode", _mv.MV_TRIGGER_MODE_ON),
                             ("TriggerSource", _mv.MV_TRIGGER_SOURCE_SOFTWARE)):
                ret = cam.MV_CC_SetEnumValue(key, val)
                if ret != 0:
                    raise RuntimeError(
                        f"{key} for on-demand acquisition refused "
                        f"({_err(ret)}) — pass acquisition=\"continuous\"")

        # stream config — best-effort: sensors have step constraints, so
        # every set is attempted and the ACTUALS are read back (honest
        # stream_actual, same contract as the D405 fallback ladder).
        if stream:
            for key in ("Width", "Height"):
                want = stream.get(key.lower())
                if want:
                    try:
                        cam.MV_CC_SetIntValue(key, int(want))
                    except Exception:
                        pass
        # fps cap — and when NOT requested, disable the persistent cap a
        # previous session may have left so the camera runs at its max.
        fps = stream.get("fps") if stream else None
        try:
            if fps:
                cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
                cam.MV_CC_SetFloatValue("AcquisitionFrameRate", float(fps))
            else:
                cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", False)
        except Exception:
            pass

        self.width = self._get_int("Width")
        self.height = self._get_int("Height")
        try:
            actual_fps = round(self._get_float("ResultingFrameRate"), 2)
        except Exception:
            actual_fps = None
        if self._acquisition != "continuous":
            actual_fps = None          # on demand: there is no rate
        self.stream = {"width": self.width, "height": self.height,
                       "fps": actual_fps}
        self.stream_actual = dict(self.stream)

        # Same contract for an explicitly requested width/height. Sensors
        # have step constraints, so a request can land on a neighbouring
        # legal value — which is exactly the silent geometry change that
        # invalidates authored ROIs. fps is NOT checked: a frame-rate cap
        # the sensor cannot meet costs throughput, not pixel coordinates.
        if stream:
            want_w, want_h = stream.get("width"), stream.get("height")
            if (want_w and int(want_w) != self.width) or \
               (want_h and int(want_h) != self.height):
                raise RuntimeError(
                    "stream %sx%s not applied — the camera is running at "
                    "%dx%d. Sensor step constraints can round a request to "
                    "a neighbouring legal size; accepting that silently "
                    "would move every ROI authored against the requested "
                    "geometry."
                    % (want_w, want_h, self.width, self.height))

        # exposure: manual (µs) pins ExposureAuto=Off; None = continuous auto
        if exposure is not None:
            self.set_exposure(exposure, _locked=False)
        else:
            cam.MV_CC_SetEnumValue("ExposureAuto", 2)   # Continuous
            self.exposure_auto = True

        # gain: manual (dB) pins GainAuto=Off; None = continuous auto. A
        # model without a GainAuto node (mono/entry) has no auto to turn
        # on; an authored gain on one fails loudly in set_gain.
        if gain is not None:
            self.set_gain(gain, _locked=False)
        elif self._has_enum("GainAuto"):
            self.auto_gain(True, _locked=False)
        else:
            self.gain_auto = None

        # white balance: authored cfg else continuous auto
        self.white_balance(wb or {"auto": True}, _locked=False)

        ret = cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise RuntimeError(f"MV_CC_StartGrabbing failed ({_err(ret)})")

        # On demand + auto exposure/WB: the algorithms converge on frames
        # they never see between captures. Feed them a burst now so the
        # first real capture is already settled; afterwards every capture
        # nudges them one step (fixed exposure/gain in the config makes
        # this moot — and is the better practice for detection anyway).
        # Adaptive: stops when the image itself stops changing, so a
        # warm camera costs ~4 frames and a cold dark boot gets the ~24
        # it was measured to need; capped at 40 frames / 8 s wall-clock.
        if self._acquisition != "continuous" and (
                exposure is None or gain is None or not wb
                or wb.get("auto") or wb.get("once")):
            self._warmup()

        # intrinsics: authored (scaled from native_res) else nominal
        # placeholder — a C-mount lens is interchangeable, so there is no
        # honest default focal; width ≈ 53° HFOV is a drawing-grade guess.
        if K is not None and D is not None:
            K_, D_ = np.array(K, dtype=float), np.array(D, dtype=float)
            sx = sy = 1.0
            if native_res is not None:
                sx = self.width / float(native_res[0])
                sy = self.height / float(native_res[1])
            self.intr = _HikIntrinsics(
                self.width, self.height,
                K_[0, 0] * sx, K_[1, 1] * sy, K_[0, 2] * sx, K_[1, 2] * sy,
                list(D_[:5]))
            self.intr_source = "override"
        else:
            self.intr = None
            self.intr_source = "nominal"
        self._nominal = _HikIntrinsics(
            self.width, self.height,
            float(self.width), float(self.width),
            self.width / 2.0, self.height / 2.0)

    def _close_handle_quiet(self):
        cam, self._cam = self._cam, None
        self._buf = None
        if cam is not None and _mv is not None:
            for call in ("MV_CC_StopGrabbing", "MV_CC_CloseDevice",
                         "MV_CC_DestroyHandle"):
                try:
                    getattr(cam, call)()
                except Exception:
                    pass

    def close(self):
        self.record_stop()
        self._watch_stop.set()
        with self._sdk_lock:
            self._close_handle_quiet()
        self._set_state("down", "closed")
        return True

    # ── Presence monitor → AutoRecover trigger (D405 hotplug parity) ─

    def _on_sdk_exception(self, msg_type, _user):
        """MV_CC_RegisterExceptionCallBack target — runs on an SDK thread:
        flag only, the watcher does the work."""
        if (int(msg_type) & 0xFFFFFFFF) == _DEV_DISCONNECT:
            self._session_lost.set()

    def _watch_start(self):
        if self._watch_thread is not None and self._watch_thread.is_alive():
            return
        self._watch_stop.clear()

        def _loop():
            # ONE rule for an open camera: it is judged by its own
            # session, never by a probe of the network. It is DOWN only
            # when it cannot deliver a frame AND its session cannot be
            # rebuilt — the two authorities, both through _heal:
            #   * the SDK's session-lost event (its control-channel
            #     heartbeat), between grabs — handled here;
            #   * a grab that cannot be served — get_all.
            # Broadcast discovery and a 1 s ping are NOT signs of life of
            # an open camera: on a streaming link their replies are lost
            # with the camera fine. Measured: 2026-11-24, 5 false downs in
            # 17 min on the robot camera during a run, 3,531 pings none
            # missed; 2026-11-30, both cameras down at the same instant
            # right after open (one shared enumeration) — each a paused
            # run, and the watcher itself closed the working session.
            # So probes answer one question only, while DOWN: is the lost
            # camera back? -> fire the AutoRecover trigger (cooldown).
            cooldown = 10.0
            last_fire = 0.0
            while not self._watch_stop.is_set():
                lost = self._session_lost.wait(3.0)
                if self._watch_stop.is_set():
                    return
                if lost:
                    self._session_lost.clear()
                    if self.state == "ok":
                        self._heal("the SDK lost the GigE session (control-channel heartbeat)")
                    continue
                if self.state != "down" or not (self.serial_number or self.ip):
                    continue
                if self._present() and (time.monotonic() - last_fire) >= cooldown:
                    last_fire = time.monotonic()
                    with self._listeners_lock:
                        cbs = list(self._available_listeners)
                    for cb in cbs:
                        try:
                            cb()
                        except Exception:
                            pass

        self._watch_thread = threading.Thread(
            target=_loop, daemon=True,
            name=f"hik-watch-{self.serial_number}")
        self._watch_thread.start()

    def _heal(self, reason):
        """The one place an open camera's trouble is settled: rebuild the
        session (recover: close, the camera answering on the network,
        reopen) — or, when it cannot be rebuilt, recover leaves it DOWN,
        which pauses a run. True when the session is back.

        Every heal is logged and counted (``heals``, ``last_heal``): a
        camera that needs them is a cable, a switch port or a power
        budget to look at — the alarm for the bigger issue, without a
        false pause."""
        t0 = time.monotonic()
        ok = bool(self.recover())
        dt = time.monotonic() - t0
        self.heals += 1
        self.last_heal = {"at": time.time(), "reason": reason, "rebuilt": ok, "s": round(dt, 1)}
        _log(f"camera {self.serial_number}: {reason} — "
             f"{'session rebuilt' if ok else 'NOT rebuilt, down: ' + self.msg} "
             f"in {dt:.1f} s (heal {self.heals} since start)")
        return ok

    # ── Recovery (Device protocol) ───────────────────────────────────

    def recover(self):
        with self._recover_lock:
            self._set_state("recovering", "reopening GigE session")
            # Close FIRST — the camera's GigE control channel is
            # exclusive; a half-dead session must be torn down before a
            # reopen can succeed.
            with self._sdk_lock:
                self._close_handle_quiet()
            # Fast judgment: not answering discovery -> fail NOW
            # (D405-parity fast-fail); a camera that IS answering just
            # needs the control channel re-established.
            deadline = time.time() + 6.0
            while (self.serial_number or self.ip) and time.time() < deadline:
                if self._present():
                    break
                time.sleep(0.5)
            else:
                if self.serial_number or self.ip:
                    self._set_state(
                        "down",
                        "device not answering discovery/ping — check PoE "
                        "link/power and retry")
                    return False
            ok = self.connect(**dict(self._connect_kwargs))
            return bool(ok)

    # ── Capture ──────────────────────────────────────────────────────

    def _grab_bgr(self, timeout_ms=5000, retries=2):
        """Single grab -> BGR8 ndarray (h, w, 3). MV_CC_GetImageForBGR
        converts whatever PixelFormat the sensor runs (Bayer, YUV, mono)
        to BGR in the SDK.

        Failure handling distinguishes transient from fatal:
        - MV_E_NODATA = no complete frame within the timeout. On lossy
          links (Wi-Fi) packet loss discards frames mid-assembly, so this
          is RETRYABLE — the session stays up, we retry in place, and
          only after all retries raise WITHOUT tearing down the handle.
        - anything else (disconnect, UDP errors) is fatal: release the
          session immediately — the GigE control channel is exclusive
          and a wedged session blocks the reopen that recovery needs."""
        with self._sdk_lock:
            if self._cam is None:
                raise RuntimeError(
                    f"Hikrobot camera not connected"
                    f"{' — ' + self.msg if self.msg else ''} "
                    f"(call connect() again)")
            nodata = getattr(_mv, "MV_E_NODATA", 0x80000007) & 0xFFFFFFFF
            try:
                n = self.width * self.height * 3
                if self._buf is None or len(self._buf) < n:
                    self._buf = (ctypes.c_ubyte * n)()
                else:
                    # zero between grabs: regions a lossy link failed to
                    # fill then read as black, not ghost bytes from the
                    # previous frame masquerading as image content.
                    ctypes.memset(self._buf, 0, n)
                last = 0
                for _ in range(max(1, retries + 1)):
                    if self._acquisition != "continuous":
                        self._trigger()
                    info = _mv.MV_FRAME_OUT_INFO_EX()
                    ctypes.memset(ctypes.byref(info), 0, ctypes.sizeof(info))
                    ret = self._cam.MV_CC_GetImageForBGR(
                        self._buf, n, info, int(timeout_ms))
                    if ret == 0:
                        w, h = int(info.nWidth), int(info.nHeight)
                        return np.frombuffer(
                            self._buf, dtype=np.uint8,
                            count=w * h * 3).reshape(h, w, 3).copy()
                    last = ret & 0xFFFFFFFF
                    if last != nodata:
                        raise RuntimeError(
                            f"MV_CC_GetImageForBGR failed ({_err(ret)})")
                # NODATA through all retries: transient starvation, the
                # session itself is healthy — do NOT tear it down.
                raise _TransientGrabError(
                    f"{self.serial_number}: no complete frame within "
                    f"{timeout_ms}ms x{retries + 1} tries ({_err(last)}) — "
                    f"lossy link? retry, lower fps, or set bandwidth")
            except _TransientGrabError:
                raise
            except Exception:
                # release the wedged session; the state is the heal's to
                # set (get_all -> _heal: rebuilt, or down)
                self._close_handle_quiet()
                raise

    def get_all(self, align_to=None, alpha=None):
        """Same 9-tuple as Camera.get_all — depth/ir slots are None
        (color-only device); depth_int is the effective intrinsics."""
        before = self.net_stats()
        try:
            color_img = self._grab_bgr()
            self._stalls = 0
        except _TransientGrabError:
            # Empty grab. Lossy link (frames arriving, none complete) or
            # DEAD STREAM? Measured 2026-09-07: a link flap longer than
            # the camera's heartbeat timeout makes the camera drop the
            # control session and STOP streaming, while the SDK still
            # reports it connected and discovery still sees it — so
            # every capture answered NODATA for as long as anyone tried,
            # because nothing ever rebuilt the session. Tell the two
            # apart by the SDK's receive counter: no frame at all
            # during the whole grab window = dead -> rebuild now. When
            # the counter is unavailable, two empty grabs in a row
            # (30 s) count as dead.
            after = self.net_stats().get("recv_frames")
            b = before.get("recv_frames")
            dead = b is not None and after == b
            self._stalls += 1
            if not (dead or self._stalls >= 2):
                raise                       # lossy: session fine, retry
            if not self._heal("a capture brought no frame — the stream is dead"):
                raise
            self._stalls = 0
            color_img = self._grab_bgr()
        except Exception as ex:
            # Fatal grab failure. On lossy links the SDK latches the
            # device DISCONNECTED after one lost control reply (its own
            # heartbeat included) — rebuild the session once (when the
            # camera answers) and retry the grab.
            if not self._heal(f"a capture failed: {ex}"):
                raise
            color_img = self._grab_bgr()
        else:
            self._report_loss(before)
        if self.state != "ok":
            self._set_state("ok", "")
        depth_int = self.intr if self.intr is not None else self._nominal
        return (None, None, None, None, None, color_img, depth_int,
                None, time.time())

    def _report_loss(self, before):
        """A served capture that still lost packets or frames on the way
        (resent or dropped) is logged — never a state change: the frame
        arrived. A camera that keeps doing it has a link to look at."""
        after = self.net_stats()
        lp = after.get("lost_packets", 0) - before.get("lost_packets", 0)
        lf = after.get("lost_frames", 0) - before.get("lost_frames", 0)
        if before and after and (lp > 0 or lf > 0):
            _log(f"camera {self.serial_number}: a capture lost {lp} packet(s), "
                 f"{lf} frame(s) on the link (frame still delivered)")

    def _trigger(self):
        """Fire one software trigger. The SDK buffer is cleared first: a
        frame from an earlier trigger nobody collected must not pass as
        the fresh one. A refused trigger is a dead control channel, not
        a lossy link — let it surface as fatal so the session rebuilds."""
        try:
            self._cam.MV_CC_ClearImageBuffer()
        except Exception:
            pass
        ret = self._cam.MV_CC_SetCommandValue("TriggerSoftware")
        if ret != 0:
            raise RuntimeError(f"TriggerSoftware failed ({_err(ret)})")

    def _frame_mean(self, fr):
        """Mean of a discarded frame's raw payload bytes — brightness.
        Byte-mean of a packed 10/12-bit or Bayer buffer is not photometric,
        but warm-up only compares consecutive frames of the SAME format,
        where it moves with the scene. Subsampled (~64k bytes) so a 6 MB
        frame costs microseconds. None when the buffer can't be read."""
        try:
            info = fr.stFrameInfo
            size = int(getattr(info, "nFrameLenEx", 0) or info.nFrameLen)
            if size <= 0 or not fr.pBufAddr:
                return None
            buf = ctypes.string_at(fr.pBufAddr, size)
            step = max(1, size // 65536)
            return float(np.frombuffer(buf, np.uint8)[::step].mean())
        except Exception:
            return None

    def _warmup(self, n=40, deadline_s=30.0, window=4):
        """Adaptive warm-up: trigger+grab rounds, frames discarded, until
        auto exposure has settled — as many frames as the scene needs, no
        more. Judged on a WINDOW of the last ``window`` frames, on every
        signal that can be read, and settled only when ALL of them are
        flat across the window:

          - frame mean brightness, within max(1%, 2 gray levels);
          - ExposureTime, within 2%;
          - Gain, within 0.5 dB.

        Why all three, measured 2026-09-07 on two MV-CU060-10GC:
          - consecutive-frame deltas were the first bug: a cold dark ramp
            climbs ~2 gray levels a frame, three small steps read as
            "steady", the burst stopped with the image still dark. A
            window sees the spread of a ramp; a real plateau has none.
          - pixels alone were the second bug: on the darker camera the
            first frames are pitch black (mean ~1) — flat, because the
            image is clipped at the floor while exposure is still
            climbing behind it. ExposureTime/Gain are what the algorithm
            actually moves, and they keep moving through a black image;
            they flatten only when it has truly finished (or hit its
            limit, in which case nothing more is coming anyway).
        Unreadable signals are skipped (entry models without a Gain
        node); no readable signal at all → a fixed 12 frames. A warm
        camera exits in 4 frames; a cold dark boot rides its ~24-frame
        climb to the top.

        Cannot hang, cannot fail the connect. The hang guard is the miss
        logic: a grab timeout BEFORE the first frame is routine (the GigE
        stream channel is still coming up after StartGrabbing) and up to
        3 are retried; a miss AFTER frames have flowed is a dead stream
        and stops the burst at once — a dead stream costs at most ~6 s.
        The frame cap ``n`` bounds a scene that never settles. The
        wall-clock ``deadline_s`` is only a backstop for a pathological
        slow-but-alive stream and is deliberately generous: a full burst
        legitimately takes up to ~10 s here (6 MB frames plus the ramp),
        and an earlier 8 s deadline cut exactly that short. Any exception
        returns quietly; every grabbed buffer is freed. Best effort: the
        verification grab that follows decides the connect."""
        try:
            deadline = time.monotonic() + float(deadline_s)
            blind = misses = frames = 0
            hist = {"mean": [], "expo": [], "gain": []}
            for _ in range(int(n)):
                if time.monotonic() >= deadline:
                    return
                self._trigger()
                fr = _mv.MV_FRAME_OUT()
                ctypes.memset(ctypes.byref(fr), 0, ctypes.sizeof(fr))
                if self._cam.MV_CC_GetImageBuffer(fr, 2000) != 0:
                    misses += 1
                    if frames or misses >= 3:
                        return          # dead stream — stop asking
                    continue            # stream still coming up
                try:
                    mean = self._frame_mean(fr)
                finally:
                    try:
                        self._cam.MV_CC_FreeImageBuffer(fr)
                    except Exception:
                        pass
                frames += 1
                misses = 0
                sample = {"mean": mean}
                for key, node in (("expo", "ExposureTime"), ("gain", "Gain")):
                    try:
                        sample[key] = float(self._get_float(node))
                    except Exception:
                        sample[key] = None
                if all(v is None for v in sample.values()):
                    blind += 1          # no signal: run the fixed count
                    if blind >= 12:
                        return
                    continue
                for key, val in sample.items():
                    if val is not None:
                        hist[key] = (hist[key] + [float(val)])[-int(window):]
                readable = [k for k in hist if hist[k]]
                if not readable or any(len(hist[k]) < int(window)
                                       for k in readable):
                    continue
                flat = True
                for k in readable:
                    vals = hist[k]
                    center = sum(vals) / len(vals)
                    tol = {"mean": max(2.0, 0.01 * center),
                           "expo": 0.02 * max(center, 1e-6),
                           "gain": 0.5}[k]
                    if max(vals) - min(vals) > tol:
                        flat = False
                        break
                    if k == "mean" and readable == ["mean"] and \
                            not (8.0 < center < 247.0):
                        flat = False    # clipped and blind: not settled
                        break
                if flat:
                    return              # every signal flat: settled
        except Exception:
            pass

    def net_stats(self):
        """Stream health from the SDK's receiver: {"recv_frames",
        "lost_frames", "lost_packets", "recv_bytes", "packet_delay"}.
        Counted since StartGrabbing. {} when not streaming — the SDK
        only answers while grabbing."""
        with self._sdk_lock:
            if self._cam is None or _mv is None:
                return {}
            try:
                det = _mv.MV_MATCH_INFO_NET_DETECT()
                ctypes.memset(ctypes.byref(det), 0, ctypes.sizeof(det))
                info = _mv.MV_ALL_MATCH_INFO()
                info.nType = _mv.MV_MATCH_TYPE_NET_DETECT
                info.pInfo = ctypes.cast(ctypes.pointer(det), ctypes.c_void_p)
                info.nInfoSize = ctypes.sizeof(det)
                if self._cam.MV_CC_GetAllMatchInfo(info) != 0:
                    return {}
                return {"recv_frames": int(det.nNetRecvFrameCount),
                        "lost_frames": int(det.nLostFrameCount),
                        "lost_packets": int(det.nLostPacketCount),
                        "recv_bytes": int(det.nReceiveDataSize),
                        "packet_delay": int(getattr(self, "packet_delay_actual", 0))}
            except Exception:
                return {}

    # ── Intrinsics (mirrors Camera) ──────────────────────────────────

    def camera_matrix(self, depth_int, ratio=1):
        return np.array([[ratio * depth_int.fx, 0., ratio * depth_int.ppx],
                         [0., ratio * depth_int.fy, ratio * depth_int.ppy],
                         [0., 0., 1.]])

    def dist_coeffs(self, depth_int):
        return np.array(depth_int.coeffs)

    def get_K(self, stream="color"):
        i = self.intr if self.intr is not None else self._nominal
        return [[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]]

    def get_D(self, stream="color"):
        i = self.intr if self.intr is not None else self._nominal
        return [float(v) for v in i.coeffs]

    # ── Exposure / gain (real knobs on this sensor, µs like the D405) ─

    def _quiet_session_op(self, fn):
        """Run ``fn`` against a fresh session that NEVER starts the
        stream. Control is fully reliable before StartGrabbing (every
        connect proves it) and hopeless while streaming on a saturated
        link — so for lossy links this is the only correct home for
        settings access. Camera registers persist across sessions, so
        anything ``fn`` sets sticks for the next streaming session.
        Afterwards the session is left CLOSED — not the camera down: it
        is there and fine, and the next grab reopens it (get_all's heal,
        logged)."""
        _log(f"camera {self.serial_number}: a settings change on a lossy link — the "
             f"stream is closed for it and reopens on the next picture")
        with self._sdk_lock:
            self._close_handle_quiet()
        last = None
        for attempt in range(3):
            # let the camera-side control lease from the previous
            # (possibly abnormally dead) session expire
            time.sleep(4.0)
            cam = None
            try:
                match = [(s, d) for s, d in self._enum_raw()
                         if d["serial_number"] == self.serial_number
                         or (self.ip and d["ip"] == self.ip)]
                if match:
                    st, _ = self._ensure_routable(*match[0], self.ip)
                elif self.ip and _ping(self.ip):
                    st = self._device_info_for_ip(self.ip)
                else:
                    raise RuntimeError("device not present")
                cam = _mv.MvCamera()
                with _SDK_GATE:
                    if cam.MV_CC_CreateHandle(st) != 0:
                        raise RuntimeError("CreateHandle failed")
                    ret = cam.MV_CC_OpenDevice(_mv.MV_ACCESS_Exclusive, 0)
                if ret != 0:
                    raise RuntimeError(f"quiet open failed ({_err(ret)})")
                try:
                    cam.MV_GIGE_SetGvcpTimeout(300)
                    cam.MV_GIGE_SetRetryGvcpTimes(10)
                except Exception:
                    pass
                with self._sdk_lock:
                    self._cam = cam
                try:
                    return fn()
                finally:
                    with self._sdk_lock:
                        self._close_handle_quiet()
            except Exception as ex:
                last = ex
                if cam is not None and self._cam is not cam:
                    try:
                        cam.MV_CC_DestroyHandle()
                    except Exception:
                        pass
        raise RuntimeError(f"control op failed on quiet session: {last}")

    def _control_op(self, fn):
        """Run a GVCP control operation, surviving lossy links.

        Bench-measured physics (MV-CU060 over Wi-Fi): while the stream
        runs, the camera→host direction is saturated and control REPLIES
        essentially never arrive (20 straight SDK-level GVCP retries all
        lost); worse, the SDK's own heartbeat loses a reply within the
        FIRST SECOND of streaming and latches the device DISCONNECTED.
        Before StartGrabbing the same operations always succeed.

        So: on a link the caller declared lossy (packet_delay/binning
        set at connect), settings access runs in a dedicated quiet
        session — no stream ever started — via _quiet_session_op, and
        the streaming session is rebuilt on the next grab. Wired links
        call straight through, and a failure is THAT operation's error
        (a node the camera refuses, a value out of range), raised as it
        is: it never tears down a working session. (It used to fall back
        to the quiet session, which closed the stream and published the
        camera down — a refused white-balance read paused a run,
        2026-11-30.)"""
        if self._cam is None and self.serial_number is None and self.ip is None:
            return fn()   # never connected — honest immediate error
        lossy = bool(getattr(self, "_packet_delay", None)
                     or getattr(self, "_binning", None))
        if lossy:
            return self._quiet_session_op(fn)
        return fn()

    def get_exposure(self):
        """Current exposure time in µs."""
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            with self._sdk_lock:
                return round(self._get_float("ExposureTime"), 1)
        return self._control_op(body)

    def set_exposure(self, exposure, _locked=True):
        """Pin manual exposure, in µs (same unit as the D405)."""
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            lock = self._sdk_lock if _locked else _NullCtx()
            with lock:
                self._check_range("ExposureTime", exposure)
                self._cam.MV_CC_SetEnumValue("ExposureAuto", 0)   # Off
                ret = self._cam.MV_CC_SetFloatValue("ExposureTime", float(exposure))
                if ret != 0:
                    raise RuntimeError(
                        f"ExposureTime set failed ({_err(ret)})")
                self.exposure_auto = False
                return round(self._get_float("ExposureTime"), 1)
        return self._control_op(body) if _locked else body()

    def auto_exposure(self, enable=True, _locked=True):
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            lock = self._sdk_lock if _locked else _NullCtx()
            with lock:
                self._cam.MV_CC_SetEnumValue("ExposureAuto", 2 if enable else 0)
                self.exposure_auto = bool(enable)
                return round(self._get_float("ExposureTime"), 1)
        return self._control_op(body) if _locked else body()

    # ── Gain ─────────────────────────────────────────────────────────
    # The sensor's analog gain, in dB — the GigE camera's ISO. 0 dB adds
    # no noise; auto gain drifts brightness from capture to capture.

    def get_gain(self):
        """Current gain in dB."""
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            with self._sdk_lock:
                return round(self._get_float("Gain"), 2)
        return self._control_op(body)

    def set_gain(self, gain, _locked=True):
        """Pin manual gain, in dB (GainAuto=Off)."""
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            lock = self._sdk_lock if _locked else _NullCtx()
            with lock:
                self._check_range("Gain", gain)
                ret = self._cam.MV_CC_SetEnumValue("GainAuto", 0)   # Off
                if ret != 0:
                    raise RuntimeError(f"GainAuto off failed ({_err(ret)})")
                ret = self._cam.MV_CC_SetFloatValue("Gain", float(gain))
                if ret != 0:
                    raise RuntimeError(f"Gain set failed ({_err(ret)})")
                self.gain_auto = False
                return round(self._get_float("Gain"), 2)
        return self._control_op(body) if _locked else body()

    def auto_gain(self, enable=True, _locked=True):
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            lock = self._sdk_lock if _locked else _NullCtx()
            with lock:
                ret = self._cam.MV_CC_SetEnumValue("GainAuto", 2 if enable else 0)
                if ret != 0:
                    raise RuntimeError(f"GainAuto set failed ({_err(ret)})")
                self.gain_auto = bool(enable)
                return round(self._get_float("Gain"), 2)
        return self._control_op(body) if _locked else body()

    # ── White balance ────────────────────────────────────────────────

    def white_balance(self, cfg, _locked=True):
        """{"auto": True} continuous, {"once": True} converge-then-hold,
        {"hold": True} freeze the current ratios, {"ratios": {"red": r,
        "green": g, "blue": b}} pin them (BalanceRatio, 1024 = unity)."""
        cfg = dict(cfg or {})
        if cfg.get("ratios"):
            ratios = {k: int(cfg["ratios"][k]) for k in ("red", "green", "blue")}
            def body():
                if self._cam is None:
                    raise RuntimeError("Hikrobot camera not connected")
                lock = self._sdk_lock if _locked else _NullCtx()
                with lock:
                    ret = self._cam.MV_CC_SetEnumValue("BalanceWhiteAuto", 0)   # Off
                    if ret != 0:
                        raise RuntimeError(f"white balance set failed ({_err(ret)})")
                    for name, sel in (("red", 0), ("green", 1), ("blue", 2)):
                        ret = self._cam.MV_CC_SetEnumValue("BalanceRatioSelector", sel)
                        if ret == 0:
                            ret = self._cam.MV_CC_SetIntValue("BalanceRatio", ratios[name])
                        if ret != 0:
                            raise RuntimeError(f"BalanceRatio {name} set failed ({_err(ret)})")
                self.wb_cfg = {"ratios": dict(ratios)}
                return dict(self.wb_cfg)
            return self._control_op(body) if _locked else body()
        if cfg.get("auto"):
            val, store = 2, {"auto": True}       # Continuous
        elif cfg.get("once"):
            val, store = 1, {"once": True}       # Once (holds after converge)
        elif cfg.get("hold"):
            val, store = 0, {"hold": True}       # Off (freeze current)
        else:
            raise ValueError(
                'wb needs {"auto": True}, {"once": True}, {"hold": True} '
                'or {"ratios": {"red": r, "green": g, "blue": b}}')

        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            lock = self._sdk_lock if _locked else _NullCtx()
            with lock:
                ret = self._cam.MV_CC_SetEnumValue("BalanceWhiteAuto", val)
                if ret != 0:
                    raise RuntimeError(
                        f"white balance set failed ({_err(ret)})")
            self.wb_cfg = store
            return dict(self.wb_cfg)
        return self._control_op(body) if _locked else body()

    def white_balance_info(self):
        """The white balance in force: ``cfg`` as last set, and the
        camera's current red / green / blue ratios (BalanceRatio, 1024 =
        unity) — what a ``once`` settled on, what ``hold`` keeps.

        ``ratios`` is None while the camera's white balance is on auto
        (BalanceWhiteAuto Continuous / Once): the camera owns them then
        and refuses the channel selector (MV_E_GC_ACCESS, measured on an
        MV-CU060). Read them after a ``hold``. Never writes otherwise."""
        def body():
            if self._cam is None:
                raise RuntimeError("Hikrobot camera not connected")
            ratios = {}
            with self._sdk_lock:
                if self._get_enum("BalanceWhiteAuto") != 0:      # 0 = Off: ratios held, readable
                    return {"cfg": dict(self.wb_cfg), "ratios": None}
                for name, sel in (("red", 0), ("green", 1), ("blue", 2)):
                    ret = self._cam.MV_CC_SetEnumValue("BalanceRatioSelector", sel)
                    if ret != 0:
                        raise RuntimeError(f"BalanceRatioSelector set failed ({_err(ret)})")
                    ratios[name] = self._get_int("BalanceRatio")
            return {"cfg": dict(self.wb_cfg), "ratios": ratios}
        return self._control_op(body)


class _TransientGrabError(RuntimeError):
    """A grab timed out without a complete frame (packet loss on a lossy
    link). The session is still healthy — retry, don't reconnect."""


class _NullCtx(object):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
