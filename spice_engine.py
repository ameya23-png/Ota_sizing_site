"""spice_engine.py  (Teammate 2)

Two-stage Miller OTA on SkyWater 130nm, simulated headless with ngspice.

CONTRACT (shared with Teammate 1):
    evaluate_circuit(x_vector) -> {"gain_db", "pm_deg", "gbw_mhz", "power_mw", "feasible"}

x_vector order (same as dataset.csv columns):
    [W_in, L_in, W_load, L_load, W_stage2, L_stage2, I_bias, C_c]
Units: W/L in um, I_bias in uA, C_c in pF.  Outputs: dB, deg, MHz, mW.

Set these env vars (or edit the config block):
    SKY130_LIB   full path to sky130.lib.spice
    NGSPICE_BIN  ngspice executable (on Windows use ngspice_con.exe)
    SPICE_MOCK=1 use a crude analytic stand-in (ONLY for testing the pipeline)
"""
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading

import numpy as np

log = logging.getLogger("spice_engine")

# ----------------------------- config ---------------------------------------
SKY130_LIB = os.environ.get("SKY130_LIB") or os.path.join(
    os.environ.get("PDK_ROOT", os.path.expanduser("~/pdk")),
    "sky130A", "libs.tech", "ngspice", "sky130.lib.spice")
# On Windows ngspice.exe is the GUI build; ngspice_con.exe is the console build.
NGSPICE_BIN = os.environ.get("NGSPICE_BIN") or ("ngspice_con" if os.name == "nt" else "ngspice")
TIMEOUT_S = 30

VDD = 1.8            # V
CL_PF = 5.0          # pF load
TAIL_RATIO = 1.0     # tail current   = TAIL_RATIO   * I_bias
STAGE2_RATIO = 8.0   # 2nd-stage curr = STAGE2_RATIO * I_bias
W_BIAS, L_BIAS = 5.0, 1.0   # reference mirror device (um)
RZ_OHMS = 0.0        # optional nulling resistor in series with Cc (0 = none)
MIN_W, MIN_L = 0.42, 0.15   # sky130 1.8V device minimums (um)

NAMES = ["W_in", "L_in", "W_load", "L_load", "W_stage2", "L_stage2", "I_bias", "C_c"]
# Search bounds. MUST match Teammate 1's bounds. Used by generate_dataset.py.
BOUNDS = {
    "W_in": (5.0, 98.0), "L_in": (0.15, 1.0),
    "W_load": (3.0, 30.0), "L_load": (0.15, 0.8),
    "W_stage2": (20.0, 98.0), "L_stage2": (0.15, 0.6),
    "I_bias": (10.0, 52.0), "C_c": (0.2, 2.0),
}
SPECS = {"gain_db": 60.0, "gbw_mhz": 50.0, "pm_deg": 60.0, "power_mw": 1.0}
PENALTY = {"gain_db": 0.0, "pm_deg": 0.0, "gbw_mhz": 0.0, "power_mw": 5.0, "feasible": False}

_call_count = 0
_lock = threading.Lock()


def get_call_count():
    """Total real SPICE calls so far (project budget: < 500)."""
    return _call_count


def reset_call_count():
    global _call_count
    _call_count = 0


# ----------------------------- setup check ----------------------------------
class SetupError(RuntimeError):
    """ngspice or the PDK is missing: a configuration fault, not a bad design."""


def check_setup(corner="tt"):
    """Raises SetupError instead of letting every simulation return PENALTY."""
    if not (shutil.which(NGSPICE_BIN) or os.path.isfile(NGSPICE_BIN)):
        raise SetupError(f"ngspice not found: '{NGSPICE_BIN}'. Set NGSPICE_BIN.")
    inc = os.path.join(os.path.dirname(SKY130_LIB), "corners", f"{corner}.spice")
    if not os.path.isfile(inc):
        raise SetupError(f"SKY130 corner file not found: '{inc}'. Set SKY130_LIB.")


# ----------------------------- netlist --------------------------------------
def build_netlist(x, corner="tt", temp=27.0, vdd=VDD):
    w_in, l_in, w_ld, l_ld, w_s2, l_s2, ib, cc = x
    vcm = 0.55 * vdd
    pdk_dir = os.path.dirname(SKY130_LIB).replace("\\", "/")
    n, p = "sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8"
    cc_branch = (f"Cc n2 out {cc:.6g}p" if RZ_OHMS <= 0 else
                 f"Cc n2 nz {cc:.6g}p\nRz nz out {RZ_OHMS:.6g}")
    return f"""* Two-stage Miller OTA, sky130
.param mc_mm_switch=0
.param mc_pr_switch=0
.include "{pdk_dir}/corners/{corner}.spice"
.temp {temp}
Vsupply vdd 0 {vdd}
Vinp inp 0 dc {vcm:.4f} ac 1
* DC unity feedback (huge L), AC open loop (huge C on inverting input)
Lfb out inn 1e9
Cfb inn 0 1e9
* bias
Iref vdd nb {ib:.6g}u
XM8 nb nb 0 0 {n} W={W_BIAS} L={L_BIAS}
XM5 ntail nb 0 0 {n} W={W_BIAS * TAIL_RATIO} L={L_BIAS}
XM7 out nb 0 0 {n} W={W_BIAS * STAGE2_RATIO} L={L_BIAS}
* first stage (M1 gate = inverting input, M2 gate = non-inverting input)
XM1 n1 inn ntail 0 {n} W={w_in:.6g} L={l_in:.6g}
XM2 n2 inp ntail 0 {n} W={w_in:.6g} L={l_in:.6g}
XM3 n1 n1 vdd vdd {p} W={w_ld:.6g} L={l_ld:.6g}
XM4 n2 n1 vdd vdd {p} W={w_ld:.6g} L={l_ld:.6g}
* second stage
XM6 out n2 vdd vdd {p} W={w_s2:.6g} L={l_s2:.6g}
{cc_branch}
CL out 0 {CL_PF}p
.nodeset v(out)={vcm:.4f} v(inn)={vcm:.4f} v(n1)={vdd - 0.8:.3f} v(n2)={vdd - 0.8:.3f} v(nb)=0.7 v(ntail)=0.3
.control
set noaskquit
op
let pwr = -i(vsupply) * {vdd} * 1000
print pwr
ac dec 30 1 10G
wrdata ac.txt v(out)
quit
.endc
.end
"""


# ----------------------------- parsing --------------------------------------
_NUM = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


def parse_ac(f, H):
    """f: freq array (Hz), H: complex out/in. Returns gain_db, gbw_mhz, pm_deg."""
    mag_db = 20 * np.log10(np.abs(H) + 1e-30)
    phase = np.degrees(np.unwrap(np.angle(H)))
    phase = phase - phase[0]                 # normalise: starts at 0 deg
    gain_db = float(mag_db[0])
    below = np.where(mag_db < 0)[0]
    if gain_db <= 0 or len(below) == 0:      # never reaches / never crosses 0 dB
        return gain_db, 0.0, 0.0
    i = below[0]
    if i == 0:
        return gain_db, 0.0, 0.0
    # interpolate crossing in log-frequency
    t = mag_db[i - 1] / (mag_db[i - 1] - mag_db[i])
    lf = np.log10(f[i - 1]) + t * (np.log10(f[i]) - np.log10(f[i - 1]))
    ugf = 10 ** lf
    ph = phase[i - 1] + t * (phase[i] - phase[i - 1])
    return gain_db, float(ugf / 1e6), float(180.0 + ph)


def _run_spice(x, corner, temp, vdd):
    with tempfile.TemporaryDirectory() as d:
        cir = os.path.join(d, "ota.cir")
        with open(cir, "w") as fh:
            fh.write(build_netlist(x, corner, temp, vdd))
        proc = subprocess.run([NGSPICE_BIN, "-b", cir], cwd=d, capture_output=True,
                              text=True, timeout=TIMEOUT_S)
        out = proc.stdout + proc.stderr
        m = re.search(r"pwr\s*=\s*" + _NUM, out)
        ac = os.path.join(d, "ac.txt")
        if not m or not os.path.exists(ac):
            raise RuntimeError("no result (non-convergence/singular matrix?): " + out[-300:])
        data = np.loadtxt(ac, ndmin=2)
        gain, gbw, pm = parse_ac(data[:, 0], data[:, 1] + 1j * data[:, 2])
        return gain, gbw, pm, float(m.group(1))


# ----------------------------- mock (testing only) --------------------------
def _mock(x, corner, temp, vdd):
    w_in, l_in, w_ld, l_ld, w_s2, l_s2, ib, cc = x
    kn = 170e-6 * {"ss": 0.85, "ff": 1.15}.get(corner, 1.0) * ((temp + 273) / 300) ** -1.5
    kp = 0.35 * kn
    i1, i2 = ib * TAIL_RATIO / 2 * 1e-6, ib * STAGE2_RATIO * 1e-6
    gm1 = np.sqrt(2 * kn * (w_in / l_in) * i1)
    gm6 = np.sqrt(2 * kp * (w_s2 / l_s2) * i2)
    a1 = gm1 / (i1 * (0.1 / l_in + 0.1 / l_ld))
    a2 = gm6 / (i2 * (0.1 / l_s2 + 0.1 / L_BIAS))
    gbw = gm1 / (2 * np.pi * cc * 1e-12)
    p2 = gm6 / (2 * np.pi * (CL_PF * 1e-12))
    z = gm6 / (2 * np.pi * cc * 1e-12)
    pm = 90 - np.degrees(np.arctan(gbw / p2)) - np.degrees(np.arctan(gbw / z))
    power = vdd * (1 + TAIL_RATIO + STAGE2_RATIO) * ib * 1e-3
    return 20 * np.log10(a1 * a2), gbw / 1e6, pm, power


# ----------------------------- public API -----------------------------------
def evaluate_circuit(x_vector, corner="tt", temp=27.0, vdd=VDD, count=True):
    """The shared contract. A failed simulation returns a penalty dict.
    Only a broken installation raises (SetupError)."""
    global _call_count
    mock = os.environ.get("SPICE_MOCK") == "1"
    if mock:
        log.warning("SPICE_MOCK=1: these are formula values, NOT ngspice results")
    else:
        check_setup(corner)
    if count:
        with _lock:
            _call_count += 1
    try:
        x = [float(v) for v in x_vector]
        if len(x) != 8:
            raise ValueError(f"x_vector needs 8 values, got {len(x)}")
        if not all(np.isfinite(x)):
            raise ValueError("x_vector contains NaN or infinity")
        for k in (0, 2, 4):
            x[k] = max(x[k], MIN_W)
        for k in (1, 3, 5):
            x[k] = max(x[k], MIN_L)
        if min(x[6], x[7]) <= 0:
            raise ValueError("I_bias and C_c must be > 0")
        if mock:
            gain, gbw, pm, power = _mock(x, corner, temp, vdd)
        else:
            gain, gbw, pm, power = _run_spice(x, corner, temp, vdd)
        vals = (gain, gbw, pm, power)
        if not all(np.isfinite(vals)):
            raise ValueError("non-finite result")
        feasible = (gain >= SPECS["gain_db"] and gbw >= SPECS["gbw_mhz"]
                    and pm >= SPECS["pm_deg"] and power <= SPECS["power_mw"])
        return {"gain_db": round(float(gain), 3), "pm_deg": round(float(pm), 3),
                "gbw_mhz": round(float(gbw), 3), "power_mw": round(float(power), 4),
                "feasible": bool(feasible)}
    except Exception as e:  # singular matrix, timeout, parse error, ...
        log.warning("SPICE failed (%s): %s", type(e).__name__, str(e)[:200])
        return dict(PENALTY)


if __name__ == "__main__":
    import time
    logging.basicConfig(level=logging.INFO)
    x0 = [20, 0.5, 10, 0.5, 40, 0.5, 10, 1.0]   # starting-point sizing
    t = time.time()
    print(evaluate_circuit(x0))
    print(f"took {time.time() - t:.2f}s, calls = {get_call_count()}")
