"""Real TRAIN replay under the previous strict ledger, qualified once on CPU."""

import json

from scripts.pcss_phase7.a03.consume import Qualification
from scripts.pcss_phase7.stages import stream
from scripts.pcss_phase7.stages.inputs import P6, BASE, REPLAY
from tools.exp18.common import require
from . import plan


def initialize():
    stream.install()
    qualification = Qualification(BASE/"a03_input/QUALIFICATION.json", 42)
    scheduled, proof = plan.schedule(qualification)
    return qualification, scheduled, proof


def selected(packet, qualification, item):
    aux, meta = qualification.bind(packet, "Q1")
    require(plan.compact(meta) == item and meta["keys"] and meta["n_count"] > 0,
            "Q1 step, trace or ROI differs")
    require(meta["classes"] == [int((aux["foreground_class"] == cls).sum()) for cls in range(1, 7)],
            "Decoder class mapping changed")
    return packet, aux, meta


def arguments():
    return (P6/"rs_a0_42_merged01", REPLAY[42][0]), dict(
        arm="pcss", plan=P6/"rs_plan_a0_42_01", plan_sha=REPLAY[42][1])


def packets(folder, qualification, items):
    """Read specific real stress or smoke packets. Audit explicitly shortened CPU reads."""
    from scripts.pcss_phase6b.replay_s.stream import ReplayStream
    args, kwargs = arguments()
    wanted = {item["step"]: item for item in items}
    received = {}
    with ReplayStream(*args, folder, **kwargs) as reader:
        for e in sorted({(u-1)//21 for u in wanted}):
            end = max(u for u in wanted if (u-1)//21 == e)
            iterator = reader.epoch(e)
            try:
                for packet, _ in iterator:
                    u = packet["source_step"]
                    if u in wanted:
                        require(u not in received, "Duplicate real packet")
                        received[u] = selected(packet, qualification, wanted[u])
                    if u == end:
                        break
            finally:
                iterator.close()
    require(list(received) == list(wanted) and len(items) == len(received), "Missing real TRAIN step")
    return list(received.values())


def full(folder, qualification, scheduled, committed):
    """Drain the final five-epoch block through E104. U2175..2184 never reach the model."""
    from scripts.pcss_phase6b.engine.prefetch import ReplayPool
    args, kwargs = arguments()
    next_update = committed
    start = 0 if not committed else scheduled[committed-1]["step"]//21
    require(0 <= committed < len(scheduled) == plan.N, "Formal clock")
    with ReplayPool(*args, folder, **kwargs, workers=5, last_epoch=104, ram_mib=6144, timeout=420) as pool:
        for e in range(start, 104):
            for packet, _ in pool.epoch(e):
                u = packet["source_step"]
                if next_update < plan.N and u == scheduled[next_update]["step"]:
                    yield selected(packet, qualification, scheduled[next_update])
                    next_update += 1
            if e % 5 == 4:
                pool.assert_idle()
        pool.assert_idle()
    proof = json.loads((folder/"POOL.json").read_bytes())
    require(not proof["cancelled"] and len(proof["history"]) == 104-start and all(
        row["received"] == row["consumed"] == 21 and row["epoch"] == start+n+1
        for n, row in enumerate(proof["history"])) and next_update == plan.N, "Incomplete strict replay")
