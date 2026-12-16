"""Read-only storage sizing for V1.1, measured B01/B02 anchors and planning envelopes.

No files are opened except the version-controlled budget and public Smoke receipt.
The two proposed routes are sensitivity cases only, never executable admission or release gates.
"""
import argparse
import json
import math
from pathlib import Path

M, G = 2**20, 2**30
HERE = Path(__file__).resolve().parents[3]
BASE = 10*G + 768*M
SMALL, P2 = 184316623, 52445273
NANO, J1, PCSS = 50000590, 50403962, 50709030
PRED = (5141646, 9691496)
DEFAULT = (15530000000, 9452081152)
ROSTER = ("B01", "B02", "S01", "S02", "S03", "S04", "B03P", "B03", "B04", "B05",
          "D01", "D02AP", "D02NP", "D02A", "D02N", "D03")
# The free-space anchor already includes retained B01 and the B02 Smoke.
ORDER = ("B02", "B04", "B05", "D01", "S01", "S02", "S03", "S04",
         "B03P", "B03", "D02AP", "D02NP", "D02A", "D02N", "D03")
REPEAT = ("R1", "R2", "R3", "R4", "F1", "F2", "F3", "F4")


def vector(i, j):
    return int(i), int(j)


def plus(x, y):
    return x[0]+y[0], x[1]+y[1]


def minus(x, y):
    return x[0]-y[0], x[1]-y[1]


def upstream(name, high, data):
    kd = name == "B03P"
    # 20 post-initial states, one cold start, the Smoke states, two prefixes
    # plus allowances for the probe, ledger and session files. No releases.
    w = ((19, 21) if kd else (31, 34))[high]*M
    cold = (8 if kd else 14)*M
    aux = (16, 48)[high]*M
    prefix = (7 if kd else 10)*M
    smoke = (w if kd else cold+2*w)+prefix+aux//4
    formal = cold+20*w+prefix+3*aux//4
    gate = 9*G+24*(w+M) if kd else 10*G+22*w+256*M
    if data:
        if kd:
            raise ValueError("The B03P sizing assumes a system-only run")
        state = cold + 20*w
        trial = cold + 2*w
        return (vector(smoke-trial, trial), vector(10*G+256*M, G+22*w),
                vector(formal-state, state), vector(formal-state, state))
    return vector(smoke, 0), vector(gate, 0), vector(formal, 0), vector(formal, 0)


def downstream(name, high, data):
    short = name.startswith(("S", "F"))
    small = name == "B04"
    if small and not data:
        raise ValueError("Small is dual-only")
    w = {"B04": SMALL, "B05": P2, "D01": PCSS, "S02": J1, "S04": J1, "F02": J1, "F04": J1}.get(name, NANO)
    if name in REPEAT:
        w = P2 if high else NANO
    cold = w if short else math.ceil(w*.51)
    n = 10 if short else 40
    # Both roles, one validation boundary. High uses the larger observed
    # Smoke with the workflow's 1.35 factor for the payload projection.
    p = PRED[1] if name == "B02" else PRED[high]
    pred = math.ceil(p*1.35/M)*M
    per = pred if high else min(p, PRED[0])
    size = (math.ceil(w/M)+2)*M
    k = 4 if high else 2  # union of Best and the two most recent checkpoints
    overhead = ((16, 48) if short else (32, 96))[high]*M
    smoke = (0, 0) if name == "B02" else vector(p+overhead//4+(0 if data else cold+w), cold+w if data else 0)
    if data:
        if small:
            need = vector(BASE+40*pred, G+42*size)
        else:
            # Preserve the whole historical component-wise allowance on the
            # corresponding mount; do not weaken either fixed reserve.
            divisor = 3 if short else 1
            need = vector(BASE+math.ceil(40*pred/divisor), G+math.ceil(44*size/divisor))
    else:
        need = vector(BASE+(44*size+40*pred)//(3 if short else 1), 0)

    def files(count):
        return vector(count*per+3*overhead//4+(0 if data else cold+count*w), cold+count*w if data else 0)

    return smoke, need, files(n), files(k)


def profile(name, high, data):
    if name.endswith("P"):
        return upstream(name, high, data)
    return downstream(name, high, data or name == "B04")


def simulate(order, routed, high, free=DEFAULT):
    events = []
    for name in order:
        smoke, gate, spent, saved = profile(name, high, name in routed)
        after = minus(free, smoke)
        headroom = minus(after, (max(8*G, gate[0]), max(G, gate[1])))
        peak = minus(after, spent)
        free = minus(after, saved)
        events.append((name, headroom, peak, free, plus(smoke, spent), plus(smoke, saved)))
    return events


def gib(values):
    return [round(v/G, 3) for v in values]


def scenario(repeat, route, high, free, per_arm, completed=()):
    order = tuple(name for name in ORDER if name not in completed) + (REPEAT if repeat else ())
    routed = set()
    if route in ("dual", "dual_d02"):
        routed = set(order) - {"B02", "B03P", "D02AP", "D02NP"}
    if route == "dual_d02":
        routed |= {"D02AP", "D02NP"}
    events = simulate(order, routed, high, free)

    def minima(field):
        return gib(min(row[field][i] for row in events) for i in (0, 1))

    peak = max(sum(minus(free, row[2])) for row in events)
    gross = sum(sum(row[4]) for row in events)
    if not completed:
        # Correct for B01 and the already-written B02 Smoke in gross totals only.
        gross += 2265638271 + 81574482 + 85442322
    result = dict(tasks=len(order)+len(completed)+1, route=route, pressure=bool(high),
                  first_deficit=next((row[0] for row in events if min(row[1]) < 0), None),
                  min_gate_margin=minima(1), min_free=minima(2), end_free=gib(events[-1][3]),
                  peak_combined_growth=round(peak/G, 3))
    result["remaining_payload" if completed else "gross_payload"] = round(gross/G, 3)
    if per_arm:
        result["detail"] = [dict(slot=task, gate_margin=gib(h), before_rotation=gib(p),
                                 after_rotation=gib(end), growth=gib(spent), retained=gib(saved))
                            for task, h, p, end, spent, saved in events]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-bytes", type=int, default=DEFAULT[0])
    parser.add_argument("--data-bytes", type=int, default=DEFAULT[1])
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--completed", nargs="+", choices=ORDER, default=[],
                        help="Additional closed arms already reflected in the two free-byte readings")
    args = parser.parse_args()
    free = args.system_bytes, args.data_bytes
    budget = json.loads((HERE/"configs/pcss_phase7/budget.json").read_bytes())
    smoke = json.loads((HERE/"results/pcss_phase7/b02/smoke_01.json").read_bytes())
    if (tuple(row["id"] for row in budget["slots"]) != ROSTER or set(ORDER) != set(ROSTER)-{"B01"}
            or budget["reserve_gib"] != 8 or budget["target"]["updates"] != 48000
            or budget["limit"]["updates"] != 69000 or min(free) <= 0
            or len(args.completed) != len(set(args.completed)) or len(args.completed) >= len(ORDER)
            or (smoke["checkpoint_bytes"], smoke["prediction_bytes"]) != (NANO, PRED[1])
            or smoke["status"] != "PASS_SMOKE" or profile("B02", 0, False)[1][0] != smoke["system_required"]
            or profile("B04", 1, False)[1][1] != 8912896000):
        raise ValueError("Unexpected sizing inputs or workflow revision")
    print(json.dumps(dict(units="GiB", pairs=["system", "data"], starting_free=gib(free),
                          assumed_order=[k for k in ORDER if k not in args.completed],
                          conditional_order=REPEAT, admission_authorized=False)))
    for repeat in (False, True):
        for route in ("current", "dual", "dual_d02"):
            for high in (0, 1):
                print(json.dumps(scenario(repeat, route, high, free, args.detail, args.completed)))


if __name__ == "__main__":
    main()
