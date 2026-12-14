"""Bounded CPU TRAIN prefetch over independent, manifest-verified ReplayStreams."""
import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from queue import Empty, Queue
import threading
from time import monotonic

from scripts.pcss_phase6b.replay_s import stream
from tools.exp18 import data
from tools.exp18.common import digest, require, sha256, write_json_exclusive

# The underlying wire format rejects any batch with >256 MiB of CPU tensors.
RESERVE = 256 * 2**20


def _charge(pair):
    packet, _ = pair
    batch = packet["native_batch"]
    tensors = [batch[k] for k in data.SIX_TENSORS] + list((packet["auxiliary"] or {}).values())
    size = sum(t.numel()*t.element_size() for t in tensors if t is not None)
    require(0 < size <= RESERVE, "Packet exceeds the TRAIN transport limit")
    return size


def _preload():
    # Import on the consumer thread before any pump is started. No RNG or threading setters.
    import numpy
    import torch
    import tools.exp15.regions
    import tools.pcss_phase2.runtime
    import scripts.pcss_phase6b.b04.adapter
    import scripts.pcss_phase6b.b02.observer


@dataclass
class _Job:
    producer: object
    epoch: int
    fifo: Queue = field(default_factory=lambda: Queue(maxsize=21))
    condition: threading.Condition = field(default_factory=threading.Condition)
    thread: threading.Thread | None = None
    held: int = 0
    peak: int = 0
    received: int = 0
    consumed: int = 0


class ReplayPool:
    """One ordered consumer. The next five-epoch block starts only on explicit request."""

    def __init__(self, root, pin, out, arm, *, plan=None, plan_sha=None, workers=2,
                 last_epoch=200, ram_mib=8192, timeout=300, probe=False):
        require(type(workers) is int and 1 <= workers <= 5 and type(last_epoch) is int
                and 1 <= last_epoch <= 200 and type(ram_mib) is int and ram_mib >= 256*workers
                and type(timeout) is int and 1 <= timeout <= 1800, "Prefetch bounds")
        if probe:
            last_epoch = 1
        self.workers = min(workers,last_epoch)
        self.last_epoch = last_epoch    # inclusive, one-based
        self.budget = ram_mib*2**20 // self.workers
        self.timeout = timeout
        self.out = Path(out).absolute()
        self.readers = [stream.ReplayStream(root, pin, self.out / f"p{i}", arm=arm,
                        plan=plan, plan_sha=plan_sha, probe=probe) for i in range(self.workers)]
        self.header, self.spec = self.readers[0].header, self.readers[0].spec
        self.stop = threading.Event()
        self.errors = Queue()
        self.jobs = {}
        self.history = []
        self.opened = self.closed = self.busy = False
        self.next_epoch = None

    def _join(self, threads, owners):
        """Bound waits, and terminate only a nonresponsive child started by this pool."""
        deadline = monotonic()+self.timeout
        for t in threads:
            t.join(max(0,deadline-monotonic()))
        stalled = [i for i,t in enumerate(threads) if t.is_alive()]
        if not stalled:
            return
        self.stop.set()
        for i in stalled:
            proc = owners[i].child
            if proc is not None and proc.poll() is None:
                proc.terminate()
        for i in stalled:
            threads[i].join(3)
            proc = owners[i].child
            if threads[i].is_alive() and proc is not None and proc.poll() is None:
                proc.kill()
                threads[i].join(5)
        raise TimeoutError("CPU producer did not respond, reject this run")

    def _parallel(self, readers, action):
        errors = Queue()

        def run(reader):
            try:
                action(reader)
            except BaseException as exc:
                errors.put(exc)

        threads = [threading.Thread(target=run,args=(reader,),daemon=True) for reader in readers]
        for thread in threads:
            thread.start()
        self._join(threads, readers)
        if not errors.empty():
            raise errors.get()

    def __enter__(self):
        out = self.out
        require(not self.opened and not self.closed and out.is_relative_to(stream.BASE) and out.resolve() == out
                and out.parent.is_dir() and not out.is_relative_to(self.readers[0].root)
                and (not self.spec["plan"] or not out.is_relative_to(self.spec["plan"]))
                and len(os.fsencode(out / "p0/ipc")) <= 82, "Use a fresh isolated short pool root")
        _preload()
        out.mkdir(exist_ok=False)
        self.opened = True
        try:
            self._parallel(self.readers, lambda reader: reader.__enter__())
        except BaseException:
            self.stop.set()
            self._shutdown()
            raise
        return self

    def _produce(self, job):
        # The only cross-process calls here are to the isolated CPU-only ReplayStream.
        # No model, CUDA, RNG access, global runtime settings or validation hooks.
        iterator = job.producer.epoch(job.epoch)
        try:
            for i in range(21):
                with job.condition:
                    while job.held+RESERVE > self.budget and not self.stop.is_set():
                        job.condition.wait(.1)
                    if self.stop.is_set():
                        return
                    job.peak = max(job.peak, job.held+RESERVE)
                pair = next(iterator)
                require(pair[0]["source_step"] == 21*job.epoch+i+1, "Out-of-order prefetch")
                cost = _charge(pair)
                with job.condition:
                    job.held += cost
                    job.received += 1
                    job.fifo.put_nowait((pair,cost))
                del pair
            require(next(iterator,None) is None, "Unexpected 22nd packet")
        except BaseException as exc:
            self.errors.put(exc)
            self.stop.set()
        finally:
            try:
                iterator.close()
            except BaseException as exc:
                self.errors.put(exc)
                self.stop.set()

    def _launch(self, reader, epoch):
        require(epoch not in self.jobs and len(self.jobs)<self.workers
                and all(j.producer is not reader for j in self.jobs.values()), "Shared CPU cursor")
        job = _Job(reader,epoch)
        job.thread = threading.Thread(target=self._produce, args=(job,), name=f"train-E{epoch+1}", daemon=True)
        self.jobs[epoch] = job
        job.thread.start()

    def _check(self):
        if not self.errors.empty():
            raise self.errors.get()
        require(self.opened and not self.stop.is_set() and not self.closed, "Prefetch stopped")

    def _dequeue(self, job):
        deadline = monotonic()+self.timeout
        while monotonic() < deadline:
            self._check()
            try:
                pair, size = job.fifo.get(timeout=.1)
            except Empty:
                continue
            with job.condition:
                job.consumed += 1
                job.held -= size
                job.condition.notify()
            self._check()
            return pair
        raise TimeoutError(f"No TRAIN batch for E{job.epoch+1} within {self.timeout} s")

    def _record(self, job):
        self.history.append(dict(epoch=job.epoch+1, reader=self.readers.index(job.producer),
                                 received=job.received, consumed=job.consumed, peak_reserved_bytes=job.peak))

    def epoch(self, epoch0):
        """Yield 21 ordered packets, never speculating across a five-epoch VAL boundary."""
        self._check()
        require(not self.busy and type(epoch0) is int and 0 <= epoch0 < self.last_epoch
                and (self.next_epoch is None or epoch0 == self.next_epoch), "Nonsequential or incomplete epoch")
        self.busy = True
        stop = min(self.last_epoch, (epoch0//5+1)*5)
        try:
            if not self.jobs:
                for i,reader in enumerate(self.readers):
                    if epoch0+i < stop:
                        self._launch(reader,epoch0+i)
            job = self.jobs[epoch0]
            for i in range(21):
                pair = self._dequeue(job)
                require(pair[0]["source_step"] == 21*epoch0+i+1, "Consumer clock")
                if i == 20:
                    self._join([job.thread],[job.producer])
                    self._check()
                    require(job.held == 0 and job.received == job.consumed == 21, "Incomplete CPU epoch")
                    self._record(job)
                    del self.jobs[epoch0]
                    self.next_epoch = epoch0+1
                    if epoch0+self.workers < stop:
                        self._launch(job.producer,epoch0+self.workers)
                    if self.next_epoch == stop:
                        self.assert_idle()
                    self.busy = False
                yield pair
                del pair
        except GeneratorExit:
            if self.busy:
                self.stop.set()
            raise
        except BaseException:
            self.stop.set()
            raise

    def assert_idle(self):
        self._check()
        require(not self.jobs and all(r.active is None for r in self.readers),
                "Join TRAIN pumps before VAL or continuation probes")

    def first_batch(self, epoch0):
        """Fresh loader after a completed block, including U106 after a smoke ending E5."""
        self.assert_idle()
        require(not self.busy and type(epoch0) is int and 0 <= epoch0 < 200
                and (not self.spec["probe"] or epoch0==0), "Invalid single-batch request")
        result = []
        try:
            self._parallel(self.readers[:1], lambda r: result.append(r.first_batch(epoch0)))
            pair, = result
            require(pair[0]["source_step"] == 21*epoch0+1, "Restore clock")
            self.assert_idle()
            self.history.append(dict(epoch=epoch0+1, reader=0, received=1, consumed=1, independent_first=True))
            return pair
        except BaseException:
            self.stop.set()
            raise

    @staticmethod
    def _close_reader(reader):
        if reader.failed and reader.child:
            reader.active = None
            reader._reap()
        else:
            reader.close()

    def _shutdown(self):
        self.closed = True
        self._parallel(self.readers, self._close_reader)

    def close(self):
        if self.closed or not self.opened:
            return
        cancelled = self.stop.is_set() or bool(self.jobs)
        self.stop.set()
        pending = list(self.jobs.values())
        try:
            self._join([j.thread for j in pending], [j.producer for j in pending])
            for j in pending:
                self._record(j)
            self.jobs.clear()
        finally:
            self._shutdown()
        if not self.errors.empty():
            raise self.errors.get()
        receipts = [sha256(r.out/"STREAM.json") for r in self.readers]
        write_json_exclusive(self.out/"POOL.json", dict(manifest=self.spec["manifest"], arm=self.spec["arm"],
            seed=self.spec["seed"], recipe=self.spec["recipe"], plan_sha=self.spec["plan_sha"],
            workers=self.workers, last_epoch=self.last_epoch, per_reader_tensor_bytes=self.budget,
            stream_sha256=self.spec["stream"], prefetch_sha256=sha256(__file__), receipts=receipts,
            cancelled=cancelled, history=self.history))

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def main():
    parser = argparse.ArgumentParser(description="CPU-only pooled TRAIN verification, no model or GPU")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=stream.ARMS, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ram-mib", type=int, default=8192)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=5)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--restore", action="store_true", help="After E5, check independently replayed first E6 batch")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and 1 <= args.start <= args.end <= 200
            and (not args.probe or args.end == 1) and (not args.restore or args.end == 5), "Verification scope")
    _preload()
    import torch
    torch.set_num_threads(1)
    baseline = data.cpu_rng_snapshot()
    start = monotonic()
    epochs = []
    restore = None
    with ReplayPool(args.root, args.manifest, args.out, args.arm, workers=args.workers, plan=args.plan,
                    plan_sha=args.plan_sha, last_epoch=args.end, ram_mib=args.ram_mib, probe=args.probe) as pool:
        ready = monotonic()
        for ep in range(args.start-1,args.end):
            begin = monotonic()
            rows = []
            for packet, selected in pool.epoch(ep):
                e = packet["evidence"]
                rows.append([e["native_batch_sha256"],e["replay_trace_sha256"],e["target_bytes_sha256"],
                             e["normal_replay_sha256"],sum(selected),e.get("normal_image_count",0)])
                del packet
            require(data.cpu_rng_equal(baseline,data.cpu_rng_snapshot()) and len(rows)==21, "Epoch RNG or count")
            result = dict(epoch=ep+1, native_digest=digest([r[:2] for r in rows]),
                          auxiliary_digest=digest([r[2:] for r in rows]), slots=sum(r[5] for r in rows),
                          roi=sum(r[4] for r in rows), seconds=round(monotonic()-begin,2))
            if (ep+1)%5==0:
                pool.assert_idle()
            epochs.append(result)
            print(json.dumps(result),flush=True)
        pool.assert_idle()
        finished = monotonic()
        if args.restore:
            packet, _ = pool.first_batch(5)
            restore = dict(step=packet["source_step"], native=packet["evidence"]["native_batch_sha256"],
                           trace=packet["evidence"]["replay_trace_sha256"])
            del packet
    require(data.cpu_rng_equal(baseline,data.cpu_rng_snapshot()), "Parent RNG changed")
    summary = dict(pool_sha256=sha256(args.out/"POOL.json"), epochs=epochs, restore=restore, parent_rng_unchanged=True,
                   startup=round(ready-start,2), replay=round(finished-ready,2), overall=round(monotonic()-start,2))
    write_json_exclusive(args.out/"CHECKED.json",summary)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
