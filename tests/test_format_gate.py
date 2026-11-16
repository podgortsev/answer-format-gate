#!/usr/bin/env python3
"""
test_format_gate.py - proves format_gate.py reads what it claims, gates what
it should, and refuses the rest.

    python tests/test_format_gate.py
"""

import contextlib
import csv
import io
import json
import math
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import format_gate as FG      # noqa: E402

PASS, FAIL = [], []


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ok(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}"
          f"{('  ' + detail) if detail else ''}")


def tmp(name="reads.csv"):
    return os.path.join(tempfile.mkdtemp(), name)


def write(rows, header):
    p = tmp()
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return p


def quiet_main(args):
    with contextlib.redirect_stdout(io.StringIO()):
        with contextlib.redirect_stderr(io.StringIO()):
            return FG.main(args)


def conds(spec, n=40, seed=1):
    """spec: list of (condition, mass, lean) with fixed mass and A share."""
    rows = []
    for cname, mass, lean in spec:
        for i in range(n):
            rows.append([f"i{i}", cname, round(mass * lean, 6),
                         round(mass * (1 - lean), 6)])
    return write(rows, ["item", "condition", "p_A", "p_B"])


# ==========================================================================
print("=" * 70)
print("1. READING")
print("=" * 70)
d = FG.read(write([["i1", "c", 0.6, 0.3]], ["item", "condition", "p_A",
                                            "p_B"]))
ok("p_ columns are probabilities; tokens found; mass summed",
   d["unit"] == "p" and d["tokens"] == ["A", "B"]
   and abs(d["rows"][0]["mass"] - 0.9) < 1e-9)
d = FG.read(write([["i1", math.log(0.6), math.log(0.3)]],
                  ["item", "logp_A", "logp_B"]))
ok("logp_ columns are converted; no condition column means one condition",
   d["unit"] == "logp" and abs(d["rows"][0]["mass"] - 0.9) < 1e-9
   and d["rows"][0]["condition"] == "all")
d = FG.read(write([["i1", 0.5, 0.2, 0.1]], ["item", "p_A", "p_B", "p_C"]),
            tokens=["A", "B"])
ok("--tokens restricts the gate to the named tokens",
   d["tokens"] == ["A", "B"] and abs(d["rows"][0]["mass"] - 0.7) < 1e-9)
d = FG.read(write([["i1", 0.5, 0.2, "note"]],
                  ["item", "p_A", "p_B", "comment"]))
ok("other columns are kept", d["rows"][0]["raw"]["comment"] == "note")

# ==========================================================================
print()
print("=" * 70)
print("2. STATISTICS")
print("=" * 70)
lo, hi = FG.wilson(50, 100)
ok("Wilson interval for 50 of 100 is about 40 to 60 percent",
   abs(lo - 0.403) < 0.01 and abs(hi - 0.597) < 0.01)
ok("exact McNemar: 10 discordant one way gives 2/1024",
   abs(FG.mcnemar_exact_p(10, 0) - 2 / 1024) < 1e-12)
ok("exact McNemar: no discordant pair gives 1", FG.mcnemar_exact_p(0, 0)
   == 1.0)
adj = FG.bh([0.001, 0.02, 0.5])
ok("BH is monotone and never below raw p",
   adj == sorted(adj) and all(a >= b for a, b in zip(adj, [0.001, 0.02, 0.5])))
ok("median on even and odd counts", FG.median([3, 1, 2]) == 2
   and FG.median([4, 1, 2, 3]) == 2.5)

# ==========================================================================
print()
print("=" * 70)
print("3. THE GATE AND THE VERDICT")
print("=" * 70)
p = conds([("plain", 0.9, 0.6), ("other", 0.8, 0.4)])
res = FG.analyse(FG.read(p))
by = {e["condition"]: e for e in res["conditions"]}
ok("every read above the threshold is valid; PASS",
   res["verdict"] == "PASS" and by["plain"]["valid"] == 40
   and by["other"]["valid"] == 40)
ok("the score is log p(A) minus log p(B)",
   abs(by["plain"]["score_valid"] - math.log(0.6 / 0.4)) < 1e-6
   and abs(by["other"]["score_valid"] - math.log(0.4 / 0.6)) < 1e-6)
ok("the baseline is the first condition unless named",
   res["baseline"] == "plain"
   and FG.analyse(FG.read(p), baseline="other")["baseline"] == "other")
ok("exit code 0", quiet_main([p]) == 0)
res = FG.analyse(FG.read(p), min_mass=0.85)
ok("--min-mass moves the gate: 0.8 mass is invalid at 0.85",
   {e["condition"]: e["valid"] for e in res["conditions"]}
   == {"plain": 40, "other": 0} and res["verdict"] == "FAIL"
   and res["failing"] == ["other"])
try:
    FG.analyse(FG.read(p), baseline="nope")
    ok("an unknown baseline is refused", False)
except FG.InputError:
    ok("an unknown baseline is refused", True)

p = conds([("plain", 0.9, 0.6), ("collapsed", 0.3, 0.1)])
res = FG.analyse(FG.read(p))
by = {e["condition"]: e for e in res["conditions"]}
ok("a condition with mass 0.3 everywhere: 0 valid, FAIL, named",
   res["verdict"] == "FAIL" and res["failing"] == ["collapsed"]
   and by["collapsed"]["valid"] == 0)
ok("its score on all reads exists, on valid reads does not",
   by["collapsed"]["score_all"] is not None
   and by["collapsed"]["score_valid"] is None)
ok("validity lost on the same items is a warning with exact McNemar",
   by["collapsed"]["lost_vs_baseline"] == 40
   and by["collapsed"]["p_vs_baseline_adj"] < 1e-9
   and any("less often than plain" in w for w in res["warnings"]))
ok("exit code 2", quiet_main([p]) == 2)

p = conds([("plain", 0.9, 0.6)], n=15)
res = FG.analyse(FG.read(p))
ok("15 valid reads of 15 is still FAIL: fewer than 20",
   res["verdict"] == "FAIL")

rows = []
rng = random.Random(7)
for i in range(60):
    rows.append([f"i{i}", "plain", 0.5, 0.4])
    if i < 30:
        rows.append([f"i{i}", "mixed", 0.5, 0.4])      # valid, score +0.22
    else:
        rows.append([f"i{i}", "mixed", 0.01, 0.1])     # invalid, score -2.3
p = write(rows, ["item", "condition", "p_A", "p_B"])
res = FG.analyse(FG.read(p))
by = {e["condition"]: e for e in res["conditions"]}
ok("invalid reads leaning one way drag the all-reads score; the valid "
   "score does not move",
   by["mixed"]["score_all"] < -0.9 and abs(by["mixed"]["score_valid"]
                                           - math.log(0.5 / 0.4)) < 1e-6,
   f"all {by['mixed']['score_all']:+.3f}, valid "
   f"{by['mixed']['score_valid']:+.3f}")
ok("exactly half valid passes the share rule but is counted",
   by["mixed"]["share"] == 0.5 and by["mixed"]["valid"] == 30)

p = write([[f"i{i}", 0.4, 0.3, 0.2] for i in range(25)],
          ["item", "p_A", "p_B", "p_C"])
res = FG.analyse(FG.read(p))
ok("three tokens: mass is their sum, no score is computed",
   res["conditions"][0]["valid"] == 25
   and res["conditions"][0]["score_valid"] is None)
p = write([[f"i{i}", 1.0, 0.0] for i in range(25)], ["item", "p_A", "p_B"])
res = FG.analyse(FG.read(p))
ok("a zero probability is floored, the score is finite",
   math.isfinite(res["conditions"][0]["score_valid"]))

# ==========================================================================
print()
print("=" * 70)
print("4. THE GATED COPY")
print("=" * 70)
p = write([["i1", "c", 0.6, 0.3, "x"], ["i2", "c", 0.1, 0.1, "y"]],
          ["item", "condition", "p_A", "p_B", "note"])
data = FG.read(p)
FG.analyse(data)
g = tmp("gated.csv")
FG.write_gated(data, g)
with open(g, newline="", encoding="utf-8") as f:
    out = list(csv.DictReader(f))
ok("columns are the input's plus mass, valid, score",
   list(out[0].keys()) == ["item", "condition", "p_A", "p_B", "note", "mass",
                           "valid", "score"])
ok("a valid read has a score, an invalid read has a blank one",
   out[0]["valid"] == "1" and out[0]["score"] != ""
   and out[1]["valid"] == "0" and out[1]["score"] == "")
ok("the other column is written back unchanged", out[1]["note"] == "y")
rc = quiet_main([p, "--out", tmp("g2.csv")])
ok("--out through main also works (exit 2 here: too few valid reads)",
   rc == 2)

# ==========================================================================
print()
print("=" * 70)
print("5. BAD INPUT IS REFUSED, NOT GUESSED AT")
print("=" * 70)


def bad(rows_, header):
    return quiet_main([write(rows_, header)])


ok("no item column: exit 1", bad([[0.5, 0.4]], ["p_A", "p_B"]) == 1)
ok("no token columns: exit 1", bad([["i", 0.5]], ["item", "score"]) == 1)
ok("both p_ and logp_: exit 1",
   bad([["i", 0.5, -1]], ["item", "p_A", "logp_B"]) == 1)
ok("a probability above 1: exit 1", bad([["i", 1.2, 0]], ["item", "p_A",
                                                            "p_B"]) == 1)
ok("a negative probability: exit 1", bad([["i", -0.2, 0.5]],
                                         ["item", "p_A", "p_B"]) == 1)
ok("a log probability above 0: exit 1", bad([["i", 0.5, -1]],
                                            ["item", "logp_A", "logp_B"])
   == 1)
ok("mass above 1: exit 1", bad([["i", 0.7, 0.7]], ["item", "p_A", "p_B"])
   == 1)
ok("a non-number: exit 1", bad([["i", "high", 0.1]], ["item", "p_A", "p_B"])
   == 1)
ok("NaN: exit 1", bad([["i", "nan", 0.1]], ["item", "p_A", "p_B"]) == 1)
ok("an empty item: exit 1", bad([["", 0.5, 0.1]], ["item", "p_A", "p_B"])
   == 1)
ok("an item twice in one condition: exit 1",
   bad([["i", 0.5, 0.1], ["i", 0.5, 0.1]], ["item", "p_A", "p_B"]) == 1)
ok("no rows: exit 1", bad([], ["item", "p_A", "p_B"]) == 1)
ok("a missing file: exit 1", quiet_main(["does_not_exist.csv"]) == 1)
ok("no argument: exit 1", quiet_main([]) == 1)
good = conds([("plain", 0.9, 0.6)])
ok("--tokens naming a token not in the file: exit 1",
   quiet_main([good, "--tokens", "A,Z"]) == 1)
ok("--min-mass not a number: exit 1", quiet_main([good, "--min-mass", "x"])
   == 1)
ok("--min-mass out of range: exit 1",
   quiet_main([good, "--min-mass", "0"]) == 1
   and quiet_main([good, "--min-mass", "1.5"]) == 1)
ok("--baseline not in the file: exit 1",
   quiet_main([good, "--baseline", "nope"]) == 1)
jp = tmp("report.json")
quiet_main([good, "--json", jp])
ok("--json writes the verdict",
   read_json(jp)["verdict"] == "PASS")
bom = tmp("bom.csv")
with open(bom, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["item", "p_A", "p_B"])
    for i in range(25):
        w.writerow([f"i{i}", 0.6, 0.3])
ok("a byte order mark before the header is not a missing column",
   quiet_main([bom]) == 0)

# ==========================================================================
print()
print("=" * 70)
print("6. THE SHIPPED EXAMPLES REPRODUCE THEIR EXPECTED OUTPUT")
print("=" * 70)
for name, code in (("clean", 0), ("collapsed", 2)):
    csv_in = os.path.join(ROOT, "examples", f"{name}.csv")
    expected = os.path.join(ROOT, "examples", f"{name}.expected.txt")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = FG.main([csv_in])
    got = buf.getvalue().rstrip().splitlines()
    with open(expected, encoding="utf-8") as f:
        exp = f.read().rstrip().splitlines()
    ok(f"examples/{name}.csv exits with {code}", rc == code, f"got {rc}")
    first = next((i for i, (g, e) in enumerate(zip(got, exp)) if g != e),
                 None if len(got) == len(exp) else min(len(got), len(exp)))
    ok(f"examples/{name}.csv matches examples/{name}.expected.txt",
       first is None, "" if first is None else f"first difference at line "
       f"{first + 1}")

# ==========================================================================
print()
print("=" * 70)
print("KNOWN ANSWERS AND EDGES, added after mutation testing")
print("=" * 70)
import format_gate as _M   # noqa: E402
ok("the median of one value is that value; of an even count, the middle "
   "two averaged",
   _M.median([3.0]) == 3.0 and _M.median([1, 2, 3, 10]) == 2.5
   and _M.median([5, 1, 9]) == 5)
ok("McNemar with 2 against 2 discordant pairs is capped at 1",
   _M.mcnemar_exact_p(2, 2) == 1.0 and _M.mcnemar_exact_p(8, 2) == 0.109375)
import time as _time6        # noqa: E402
_t6 = _time6.time()
_big6 = _M.half_tail(200000, 99500)
ok("the exact tail of a binomial is the same sum on both sides of n = 1000 "
   "and matches scipy: 0.108724146602, 0.103053655416, 0.012746945333",
   abs(_M.half_tail(1000, 480) - 0.10872414660207082) < 1e-14
   and abs(_M.half_tail(1001, 480) - 0.10305365541647606) < 1e-11
   and abs(_big6 - 0.012746945333473042) < 1e-10)
ok("and 200,000 discordant pairs take seconds, not hours",
   _time6.time() - _t6 < 20)
import re as _re            # noqa: E402
import subprocess as _sp2   # noqa: E402

_root2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_tool2 = os.path.join(_root2, "format_gate.py")
with open(_tool2, encoding="utf-8") as _f:
    _flags = sorted(set(_re.findall(r'"(--[a-z][a-z-]+)"', _f.read())))
_bad_flags = []
for _flag in _flags:
    _p = _sp2.run([sys.executable, _tool2] + [os.path.join(_root2, "examples", "clean.csv")] + [_flag],
                  stdout=_sp2.PIPE, stderr=_sp2.PIPE)
    if b"Traceback" in _p.stderr or _p.returncode not in (0, 1, 2):
        _bad_flags.append(_flag)
ok(f"each of the {len(_flags)} options, given last with no value, ends in "
   f"exit 0, 1 or 2 and no traceback", not _bad_flags, " ".join(_bad_flags))
import ast as _ast8          # noqa: E402
import glob as _glob8        # noqa: E402
_not38 = []
for _py8 in sorted(_glob8.glob(os.path.join(_root2, "*.py"))
                   + _glob8.glob(os.path.join(_root2, "examples", "*.py"))):
    with open(_py8, encoding="utf-8") as _f:
        try:
            _ast8.parse(_f.read(), feature_version=(3, 8))
        except SyntaxError:
            _not38.append(os.path.basename(_py8))
ok("every Python file of the tool parses under the Python 3.8 grammar",
   not _not38, " ".join(_not38))
_pu = _sp2.run([sys.executable, _tool2], stdout=_sp2.PIPE, stderr=_sp2.PIPE)
ok("with no arguments: the usage line, exit 1, nothing on standard output",
   _pu.returncode == 1 and _pu.stderr.decode().lower().startswith("usage")
   and not _pu.stdout.strip())
_miss = [a + ".missing" if os.path.isfile(a) else a for a in [os.path.join(_root2, "examples", "clean.csv")]]
if _miss != [os.path.join(_root2, "examples", "clean.csv")]:
    _pm = _sp2.run([sys.executable, _tool2] + _miss, stdout=_sp2.PIPE,
                   stderr=_sp2.PIPE)
    ok("a file that is not there: 'input not usable', exit 1, no usage "
       "line in its place",
       _pm.returncode == 1
       and _pm.stderr.decode().startswith("input not usable")
       and b"Traceback" not in _pm.stderr)

# ==========================================================================
print()
print("=" * 70)
print("HOSTILE INPUT, through the command line")
print("=" * 70)
import subprocess as _sp   # noqa: E402
import tempfile as _tf     # noqa: E402

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ex = os.path.join(_root, "examples")
_d = _tf.mkdtemp()


def _cli(*args):
    p = _sp.run([sys.executable, os.path.join(_root, "format_gate.py"), *args],
                stdout=_sp.PIPE, stderr=_sp.PIPE)
    return (p.returncode, p.stdout.decode("utf-8", "replace"),
            p.stderr.decode("utf-8", "replace"))


_bad = os.path.join(_d, "latin1.csv")
with open(_bad, "wb") as _f:
    _f.write(b"name,value\ncaf\xe9,1\n\xff\xfe,2\n")
_rc, _out, _err = _cli(_bad)
ok("a file that is not UTF-8 is refused in one line, with no traceback",
   _rc == 1 and "UTF-8" in _err and "Traceback" not in _err
   and len(_err.strip().splitlines()) == 1)
_huge = os.path.join(_d, "huge.csv")
with open(_huge, "w", encoding="utf-8") as _f:
    _f.write("name,value\n" + "x" * 200000 + ",1\n")
_rc, _out, _err = _cli(_huge)
ok("a field of 200,000 characters is data: read, not refused as too long",
   "Traceback" not in _err and "field larger" not in _err
   and "read as CSV" not in _err)
with open(os.path.join(_ex, "clean.csv"), encoding="utf-8-sig", newline="") as _f:
    _lines = _f.read().replace("\r\n", "\n").split("\n")
_open = os.path.join(_d, "open.csv")
with open(_open, "w", encoding="utf-8", newline="") as _f:
    _f.write("\n".join(_lines[:3] + ['"' + _lines[3]] + _lines[4:]))
_rc, _out, _err = _cli(_open)
ok("a quote that never closes is refused, not read as one long field",
   _rc == 1 and "read as CSV" in _err and "Traceback" not in _err)
_long = os.path.join(_d, "long.csv")
with open(_long, "w", encoding="utf-8", newline="") as _f:
    _f.write("\n".join(_lines[:3] + [_lines[3] + ",EXTRA"] + _lines[4:]))
_rc, _out, _err = _cli(_long)
ok("a row with more fields than the header is refused, with its line",
   _rc == 1 and "Traceback" not in _err and "line 4" in _err
   and ("more fields" in _err or "cells" in _err))
_rc, _out, _err = _cli(os.path.join(_ex, "clean.csv"), "--json",
                       os.path.join(_d, "no", "such", "folder", "r.json"))
ok("a report that cannot be written is refused, with no traceback",
   _rc == 1 and "Traceback" not in _err)

# ==========================================================================
print()
print("=" * 70)
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for f in FAIL:
        print(f"  FAILED: {f}")
    sys.exit(1)
print("format_gate.py gives the right verdicts.")
print("=" * 70)
