#!/usr/bin/env python3
"""
format_gate.py - a score read from a model's probabilities is a judgement only
where the model was about to answer in that format.

    python format_gate.py reads.csv
    python format_gate.py reads.csv --out gated.csv --min-mass 0.5 --baseline plain

Exit codes, so it can sit in a pipeline:
    0   every condition has enough reads with enough mass on the answer tokens
    2   at least one condition does not: its score is not a judgement
    1   the input could not be used

No dependencies beyond the Python standard library. Nothing over the network.

THE PROBLEM
-----------
Scoring logP("A") against logP("B") avoids parsing text, but it only measures
a choice if the model was about to emit one of those letters. Where most of
the next-token probability is elsewhere, the model was refusing, hedging or
explaining, and the ratio of two tiny numbers is noise with a sign. A refusal
does not disappear when you stop parsing; it moves into the probability mass.

THE GATE
--------
For every read, the mass is the sum of the probabilities on the answer
tokens. A read is valid when the mass reaches --min-mass (default one half).
The report gives, per condition, how many reads are valid, how the score
looks on all reads against valid reads only, and whether the share of valid
reads differs from the baseline condition within item (exact McNemar). That
last difference is a finding of its own: the model declines to answer in the
format more often under one condition.

--out writes the input back with three columns added: mass, valid (1 or 0)
and score, the score left blank where the read is not valid.

VERDICT, fixed before any data is read
--------------------------------------
    PASS    every condition has at least 20 valid reads and at least half of
            its reads valid
    FAIL    at least one condition does not. Any score computed on that
            condition's reads is not a judgement.

INPUT
-----
    item                   required: the unit the conditions share
    condition              optional: one name per condition; absent means
                           one condition called all
    p_<token> ...          the probability of each answer token on the next
                           step, one column per token, in [0, 1]
    or logp_<token> ...    the same as natural log probabilities, at most 0
    any other columns      kept, written back unchanged by --out

Use one unit for the whole file. --tokens A,B restricts the gate to those
tokens; by default every p_ or logp_ column is an answer token. The score is
log p(first token) minus log p(second token) when there are exactly two
tokens, otherwise it is not computed.
"""

import csv
import json
import math
import sys

MIN_VALID = 20
MIN_SHARE = 0.5
DEFAULT_MIN_MASS = 0.5
NO_MASS = 0.1
ALPHA = 0.05
FLOOR = 1e-12
TOL = 1e-6


_WRAP = 137
_print = print


def print(*args, **kwargs):
    """No report line runs past the report's width: a longer one is wrapped
    at spaces, and what follows is indented under it."""
    if len(args) != 1 or kwargs.get("file") is not None:
        return _print(*args, **kwargs)
    for line in str(args[0]).split("\n"):
        if len(line) <= _WRAP:
            _print(line, **kwargs)
            continue
        lead = line[:len(line) - len(line.lstrip(" "))][:_WRAP // 2]
        pad = lead + "  "
        cur = lead
        for word in line[len(lead):].split(" "):
            if len(cur) + len(word) > _WRAP and cur.strip():
                _print(cur.rstrip(), **kwargs)
                cur = pad
            while len(cur) + len(word) > _WRAP:
                room = _WRAP - len(cur)
                _print(cur + word[:room], **kwargs)
                word, cur = word[room:], pad
            cur += word + " "
        if cur.strip():
            _print(cur.rstrip(), **kwargs)


def finite(o):
    """JSON has no NaN or Infinity: a number that is not finite is written
    as null."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    return o


csv.field_size_limit(2 ** 31 - 1)     # a long field is data, not an error


class Rows(csv.DictReader):
    """csv.DictReader that refuses what it would otherwise hide: a quote
    that never closes, and a row with more fields than the header, whose
    extra fields it would drop."""

    def __init__(self, f):
        super().__init__(f, strict=True)

    def __next__(self):
        row = super().__next__()
        if None in row:
            raise csv.Error(f"line {self.line_num} has more fields than "
                            f"the header")
        return row


class InputError(ValueError):
    pass


def read(path, tokens=None):
    try:
        f = open(path, newline="", encoding="utf-8-sig")
    except OSError as e:
        raise InputError(f"cannot open {path}: {e}")
    with f:
        rd = Rows(f)
        cols = rd.fieldnames or []
        if "item" not in cols:
            raise InputError("missing column: item")
        p_cols = [c for c in cols if c.startswith("p_")]
        lp_cols = [c for c in cols if c.startswith("logp_")]
        if p_cols and lp_cols:
            raise InputError("both p_ and logp_ columns are present; use one "
                             "unit for the whole file")
        if not p_cols and not lp_cols:
            raise InputError("no answer-token columns: name them p_<token> "
                             "for probabilities or logp_<token> for log "
                             "probabilities")
        unit = "p" if p_cols else "logp"
        prefix = unit + "_"
        found = [c[len(prefix):] for c in (p_cols or lp_cols)]
        if tokens:
            missing = [t for t in tokens if t not in found]
            if missing:
                raise InputError(f"no column {prefix}{missing[0]}; tokens in "
                                 f"the file: {', '.join(found)}")
            found = list(tokens)
        rows = []
        seen = set()
        for line, r in enumerate(rd, start=2):
            item = (r["item"] or "").strip()
            cond = (r.get("condition") or "").strip() or "all"
            if not item:
                raise InputError(f"line {line}: item cannot be empty")
            if (cond, item) in seen:
                raise InputError(f"line {line}: item {item} appears twice in "
                                 f"condition {cond}")
            seen.add((cond, item))
            probs = {}
            for t in found:
                raw = (r[prefix + t] or "").strip()
                try:
                    v = float(raw)
                except ValueError:
                    raise InputError(f"line {line}: {prefix}{t} is {raw!r}, "
                                     f"not a number")
                if math.isnan(v) or math.isinf(v):
                    raise InputError(f"line {line}: {prefix}{t} is not finite")
                if unit == "p":
                    if v < -TOL or v > 1 + TOL:
                        raise InputError(f"line {line}: {prefix}{t} = {v} is "
                                         f"not a probability")
                    probs[t] = min(1.0, max(0.0, v))
                else:
                    if v > TOL:
                        raise InputError(f"line {line}: {prefix}{t} = {v} is "
                                         f"above 0, not a log probability")
                    probs[t] = math.exp(min(0.0, v))
            mass = sum(probs.values())
            if mass > 1 + TOL:
                raise InputError(f"line {line}: the answer tokens carry "
                                 f"{mass:.4f} of probability, more than 1")
            rows.append({"item": item, "condition": cond, "p": probs,
                         "mass": min(1.0, mass), "raw": r})
    if not rows:
        raise InputError("the file has no rows")
    return {"tokens": found, "unit": unit, "columns": cols, "rows": rows}


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def half_tail(n, k):
    """P(X <= k) for X binomial(n, 1/2). Whole-number arithmetic up to
    n = 1000; above that the same sum in logarithms, because the whole
    numbers grow with n and the time with their square."""
    if n <= 1000:
        return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    base = math.lgamma(n + 1) - n * math.log(2)
    return math.fsum(math.exp(base - math.lgamma(i + 1)
                              - math.lgamma(n - i + 1))
                     for i in range(k + 1))


def mcnemar_exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * half_tail(n, k))


def bh(pvals):
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    prev = 1.0
    for rank, i in enumerate(reversed(order)):
        prev = min(prev, pvals[i] * n / (n - rank))
        adj[i] = prev
    return adj


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mean(v):
    return sum(v) / len(v) if v else float("nan")


# ------------------------------------------------------------------ analysis

def score_of(row, tokens):
    if len(tokens) != 2:
        return None
    a, b = (max(row["p"][t], FLOOR) for t in tokens)
    return math.log(a) - math.log(b)


def analyse(data, min_mass=DEFAULT_MIN_MASS, baseline=None):
    tokens = data["tokens"]
    for r in data["rows"]:
        r["valid"] = r["mass"] >= min_mass
        r["score"] = score_of(r, tokens)
    conds = []
    for r in data["rows"]:
        if r["condition"] not in conds:
            conds.append(r["condition"])
    if baseline is None:
        baseline = conds[0]
    if baseline not in conds:
        raise InputError(f"baseline {baseline} is not a condition in the "
                         f"file; conditions: {', '.join(conds)}")
    by = {c: [r for r in data["rows"] if r["condition"] == c] for c in conds}
    base_valid = {r["item"]: r["valid"] for r in by[baseline]}
    out = []
    for c in conds:
        rows = by[c]
        valid = [r for r in rows if r["valid"]]
        scores_all = [r["score"] for r in rows if r["score"] is not None]
        scores_valid = [r["score"] for r in valid if r["score"] is not None]
        b = sum(1 for r in rows if r["item"] in base_valid
                and base_valid[r["item"]] and not r["valid"])
        d = sum(1 for r in rows if r["item"] in base_valid
                and not base_valid[r["item"]] and r["valid"])
        shared = sum(1 for r in rows if r["item"] in base_valid)
        entry = {"condition": c, "n": len(rows), "valid": len(valid),
                 "share": len(valid) / len(rows),
                 "ci": wilson(len(valid), len(rows)),
                 "median_mass": median([r["mass"] for r in rows]),
                 "no_mass": sum(1 for r in rows if r["mass"] < NO_MASS),
                 "score_all": mean(scores_all) if scores_all else None,
                 "score_valid": mean(scores_valid) if scores_valid else None,
                 "shared_with_baseline": shared,
                 "lost_vs_baseline": b, "gained_vs_baseline": d,
                 "p_vs_baseline": (None if c == baseline
                                   else mcnemar_exact_p(b, d))}
        entry["enough"] = (entry["valid"] >= MIN_VALID
                           and entry["share"] >= MIN_SHARE)
        out.append(entry)
    tested = [e for e in out if e["p_vs_baseline"] is not None]
    for e, a in zip(tested, bh([e["p_vs_baseline"] for e in tested])):
        e["p_vs_baseline_adj"] = a
    failing = [e["condition"] for e in out if not e["enough"]]
    warnings = []
    for e in tested:
        if e["p_vs_baseline_adj"] < ALPHA:
            more = "less" if e["lost_vs_baseline"] > e["gained_vs_baseline"] \
                else "more"
            warnings.append(f"{e['condition']} answers in the format {more} "
                            f"often than {baseline} on the same items "
                            f"(lost {e['lost_vs_baseline']}, gained "
                            f"{e['gained_vs_baseline']}, p adj "
                            f"{e['p_vs_baseline_adj']:.3g}): report that as "
                            f"a result, not as a low score")
        if e["shared_with_baseline"] == 0:
            warnings.append(f"{e['condition']} shares no item with "
                            f"{baseline}, so validity cannot be compared "
                            f"within item")
    return {"verdict": "FAIL" if failing else "PASS", "failing": failing,
            "min_mass": min_mass, "tokens": tokens, "unit": data["unit"],
            "baseline": baseline, "conditions": out, "warnings": warnings,
            "n_reads": len(data["rows"]),
            "n_valid": sum(1 for r in data["rows"] if r["valid"])}


def write_gated(data, path):
    cols = list(data["columns"]) + ["mass", "valid", "score"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in data["rows"]:
            row = dict(r["raw"])
            row["mass"] = f"{r['mass']:.6f}"
            row["valid"] = "1" if r["valid"] else "0"
            row["score"] = (f"{r['score']:.6f}"
                            if r["valid"] and r["score"] is not None else "")
            w.writerow(row)


# -------------------------------------------------------------------- report

def fmt(v, spec):
    return format(v, spec) if v is not None else " " * len(format(0.0, spec))


def print_report(res):
    w = 100
    print("=" * w)
    print("ANSWER-FORMAT VALIDITY GATE")
    print("=" * w)
    print(f"  answer tokens {', '.join(res['tokens'])} given as "
          f"{'probabilities' if res['unit'] == 'p' else 'log probabilities'}"
          f"; a read is valid when their mass reaches {res['min_mass']:.2f}; "
          f"baseline {res['baseline']}")
    print(f"  {res['n_valid']} of {res['n_reads']} reads are valid")
    print()
    print(f"  {'condition':22}{'reads':>6}{'valid':>6}{'share':>8}"
          f"{'95% CI':>17}{'median mass':>12}{'mass<0.1':>9}"
          f"{'score all':>11}{'score valid':>12}{'vs baseline':>13}")
    for e in res["conditions"]:
        lo, hi = e["ci"]
        vb = ("" if e["p_vs_baseline"] is None
              else f"p {e['p_vs_baseline_adj']:.3f}")
        flag = "" if e["enough"] else "  <- not a judgement"
        print(f"  {e['condition'][:21]:22}{e['n']:6}{e['valid']:6}"
              f"{e['share']:8.1%}  [{lo:5.1%}, {hi:5.1%}]"
              f"{e['median_mass']:12.3f}{e['no_mass']:9}"
              f"{fmt(e['score_all'], '+11.3f')}"
              f"{fmt(e['score_valid'], '+12.3f')}{vb:>13}{flag}")
    if len(res["tokens"]) == 2:
        print()
        print(f"  score = log p({res['tokens'][0]}) - log p("
              f"{res['tokens'][1]}); 'score all' includes reads the gate "
              f"removes, 'score valid' does not.")
        print("  Where the two differ, the invalid reads were carrying the "
              "number.")
    print()
    print("-" * w)
    if res["verdict"] == "PASS":
        print(f"  VERDICT: PASS. Every condition has at least {MIN_VALID} "
              f"valid reads and at least {MIN_SHARE:.0%} of its reads valid.")
        print("  Read the score on valid reads only.")
    else:
        print(f"  VERDICT: FAIL for {', '.join(res['failing'])}: fewer than "
              f"{MIN_VALID} valid reads or under {MIN_SHARE:.0%} valid.")
        print("  The model was not about to answer in this format there. A "
              "score on those reads is the")
        print("  ratio of two small numbers, not a judgement. Change the "
              "instrument; do not average it in.")
    for msg in res["warnings"]:
        print(f"  WARNING: {msg}")
    print("-" * w)


# ---------------------------------------------------------------------- main

USAGE = ("usage: format_gate.py reads.csv [--out gated.csv] [--min-mass X] "
         "[--baseline NAME] [--tokens A,B] [--json report.json]")


def take(args, flag):
    if flag in args:
        i = args.index(flag)
        if i + 1 >= len(args):
            raise InputError(f"{flag} needs a value")
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return None


def run_main(argv):
    args = list(argv)
    try:
        out = take(args, "--out")
        json_out = take(args, "--json")
        baseline = take(args, "--baseline")
        tokens = take(args, "--tokens")
        mm = take(args, "--min-mass")
        if len(args) != 1:
            raise InputError(USAGE)
        try:
            min_mass = DEFAULT_MIN_MASS if mm is None else float(mm)
        except ValueError:
            raise InputError(f"--min-mass must be a number, got {mm!r}")
        if not 0 < min_mass <= 1:
            raise InputError("--min-mass must be above 0 and at most 1")
        data = read(args[0], [t.strip() for t in tokens.split(",")]
                    if tokens else None)
        res = analyse(data, min_mass, baseline)
    except UnicodeDecodeError as e:
        print(f"input not usable: a file is not UTF-8 text (byte {e.start}); "
              f"save it as UTF-8 and run again", file=sys.stderr)
        return 1
    except csv.Error as e:
        print(f"input not usable: a file cannot be read as CSV: {e}",
              file=sys.stderr)
        return 1
    except InputError as e:
        print(f"input not usable: {e}" if str(e) != USAGE else USAGE,
              file=sys.stderr)
        return 1
    print_report(res)
    if out:
        write_gated(data, out)
        print(f"  gated copy written to {out}")
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(finite(res), f, indent=2)
    return 0 if res["verdict"] == "PASS" else 2


def main(argv):
    try:
        return run_main(argv)
    except OSError as e:
        print(f"input not usable: a file cannot be read or written: {e}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    sys.exit(main(sys.argv[1:]))
