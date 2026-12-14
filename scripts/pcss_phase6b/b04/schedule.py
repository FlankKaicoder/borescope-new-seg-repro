"""Pure offline scheduling on TRAIN candidates. No evaluation, optimization, or model dependencies."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import quantiles

from tools.exp18.common import digest, require


@dataclass(frozen=True)
class Cell:
    slot: int
    p3: int
    fg: int
    bg: int
    invalid: int
    target: str

    @property
    def supported(self):
        return self.fg > 0 and self.bg > 0 and self.invalid == 0


@dataclass(frozen=True)
class Batch:
    step: int
    native: str
    trace: str
    matching: str
    cells: dict
    original: tuple

    def budget(self, keys):
        return len(keys), len({self.cells[k].slot for k in keys})


def exposures(plan):
    return Counter(k for keys in plan for k in keys)


def aperture(rows):
    counts = exposures([r.original for r in rows])
    return int(quantiles(counts.values(), n=10, method="inclusive")[0])


def stock(roster, states, rows):
    """Sealed A0 references only. Any disqualified former selection forces an explicit new baseline."""
    require(set(states) == set(roster) and set(states.values()) <= {
        "UNREVIEWED", "REVIEWED_CANDIDATE", "HELD", "REJECTED"}, "Incomplete review state")
    held = {k for k in roster if states[k] in {"HELD", "REJECTED"}}
    # A positive initial opinion cannot by itself release an automatic flag for extra exposure.
    no_increase = {k for k in roster if roster[k]["risk"]}
    history, complete, geometry, quality = [], [], [], []
    for row in rows:
        require(len(row.original) == len(set(row.original)) and set(row.original) <= row.cells.keys()
                and row.cells.keys() <= roster.keys(), "Invalid baseline")
        old = set(row.original)
        allowed = {k for k, x in row.cells.items() if x.supported}
        usable = (allowed - held - no_increase) | ((old & allowed & no_increase) - held)
        require(old <= usable, "BLOCKED_BASELINE_REQUIRES_REBINDING: withdrawn or unsupported prior selection")
        history.append(old)
        complete.append(set(row.cells))
        geometry.append(allowed)
        quality.append(usable)
    return history, complete, geometry, quality, no_increase


def bind_candidate_plan(rows, selected, roster, review, label, seed, recipe_sha256, roster_sha256, review_sha256,
                        *, floor=9):
    """Bind an accepted recipe's own Batch list to a new *offline* same-source schedule.

    A different native recipe requires a separately validated candidate collection and baseline.
    This interface never decodes images, substitutes a prior schedule or approves actual training.
    """
    require(len(rows) == len(selected) > 0 and [r.step for r in rows] == list(range(1, len(rows)+1)),
            "Step mismatch")
    require(label in {"strict", "global_once"} and seed in {42, 142}
            and all(len(x) == 64 and all(c in "0123456789abcdef" for c in x)
                    for x in (recipe_sha256, roster_sha256, review_sha256)), "Missing bindings")
    old, _, _, quality, fixed = stock(roster, review, rows)
    require(all(len(s) == len(set(s)) for s in selected), "Repeated ROI selection")
    selected = [set(s) for s in selected]
    require(floor == 9, "Only the predeclared TRAIN low-exposure floor is supported")
    validate(rows, roster, old, selected, quality, fixed, floor, label == "strict")
    index = []
    for row, keys in zip(rows, selected, strict=True):
        slots = sorted({row.cells[k].slot for k in keys})
        sources = {}
        targets = []
        for key, cell in row.cells.items():
            if key not in keys:
                continue
            x = roster[key]
            require(sources.setdefault(cell.slot, (x["image_id"], x["n_sha256"])) ==
                    (x["image_id"], x["n_sha256"]), "Ambiguous same-source N")
            targets.append((key, cell.slot, slots.index(cell.slot), cell.target))
        require(len(sources) == len({s[0] for s in sources.values()}), "Duplicated source")
        index.append(digest([row.step, row.native, row.trace, row.matching, targets, sorted(sources.items())]))
    return digest([label, seed, recipe_sha256, roster_sha256, review_sha256, sorted(review.items()), index])


class Allocation:
    def __init__(self, roster, rows, history, quality, fixed, floor):
        self.rows, self.roster, self.fixed, self.floor = rows, roster, fixed, floor
        self.plan = [set(keys) for keys in history]
        self.initial = exposures(history)
        self.count = self.initial.copy()
        self.cls = {k: x["class_name"] for k, x in roster.items()}
        self.group = {k: x["group"] for k, x in roster.items()}
        self.band = {k: x["band"] for k, x in roster.items()}
        self.group_count = Counter(self.group[k] for keys in history for k in keys)
        self.windows = defaultdict(list)
        self.budgets = [row.budget(keys) for row, keys in zip(rows, self.plan, strict=True)]
        self.new_groups = defaultdict(set)
        self.edits = []
        for t, available in enumerate(quality):
            if self.plan[t]:
                for k in sorted(available - history[t]):
                    if k not in fixed and self.initial[k] < floor:
                        self.windows[k].append(t)

    def order(self):
        """One opportunity per low-exposure instance per pass. Prioritize first coverage and sparse groups."""
        for _ in range(self.floor):
            eligible = [k for k in self.windows if self.count[k] < self.floor]
            if not eligible:
                return
            yield from sorted(eligible, key=lambda k: (self.count[k], self.group_count[self.group[k]],
                                                        self.initial[k], len(self.windows[k]), k))

    def priority(self, k, donor, t, r):
        cell = self.rows[t].cells[k]
        target_epoch = (self.count[k] + .5) / self.floor
        return (self.band[donor] != self.band[k], -self.count[donor], -self.group_count[self.group[donor]],
                abs((t + .5) / len(self.rows) - target_epoch), -min(cell.fg, cell.bg), t, r, donor)

    def sources(self, k):
        for t in self.windows[k]:
            if k not in self.plan[t] and self.group[k] not in self.new_groups[t]:
                yield t

    def donors(self, t, label):
        for d in sorted(self.plan[t]):
            if self.cls[d] == label and self.count[d] > self.floor and d not in self.fixed:
                yield d

    def exchange(self, k, option):
        *_, t, r, d = option
        before = self.budgets[t], self.budgets[r]
        self.plan[r].remove(d)
        self.plan[t].add(k)
        self.new_groups[t].add(self.group[k])
        self.count[d] -= 1
        self.count[k] += 1
        self.group_count[self.group[d]] -= 1
        self.group_count[self.group[k]] += 1
        self.budgets[t] = self.rows[t].budget(self.plan[t])
        self.budgets[r] = self.rows[r].budget(self.plan[r])
        require((self.budgets[r], self.budgets[t]) == before, "K/S exchange changed joint distribution")
        self.edits.append(dict(mode="strict" if t == r else "global", take_step=t+1, release_step=r+1,
                               add=k, release=d, label=self.cls[k], same_band=self.band[k] == self.band[d]))

    def strict(self):
        for k in self.order():
            offers = (self.priority(k, d, t, t) for t in self.sources(k) for d in self.donors(t, self.cls[k])
                      if self.rows[t].budget(self.plan[t] - {d} | {k}) == self.budgets[t])
            best = min(offers, default=None)
            if best:
                self.exchange(k, best)
        return [set(keys) for keys in self.plan]

    def global_once(self):
        # One residual dispatch. A transfer swaps two active steps' joint (K, S) budgets.
        # It changes the counts at those steps, never the batch membership or the transform of a candidate.
        for k in self.order():
            target_by_cost = {}
            for t in self.sources(k):
                cost = (self.budgets[t], self.rows[t].budget(self.plan[t] | {k}))
                rank = self.priority(k, k, t, t)
                if cost not in target_by_cost or rank < target_by_cost[cost]:
                    target_by_cost[cost] = rank
            desired = {b for _, b in target_by_cost}
            offers = []
            for r, budget in enumerate(self.budgets):
                if budget not in desired:
                    continue
                for d in self.donors(r, self.cls[k]):
                    key = self.rows[r].budget(self.plan[r] - {d}), budget
                    if key in target_by_cost:
                        t = target_by_cost[key][-3]
                        offers.append(self.priority(k, d, t, r))
            if offers:
                self.exchange(k, min(offers))
        return [set(keys) for keys in self.plan]


def validate(rows, roster, history, scenario, quality, fixed, floor, strict):
    original = exposures(history)
    revised = exposures(scenario)
    labels = lambda keys: Counter(roster[k]["class_name"] for k in keys)
    require(all(revised[k] >= min(original[k], floor) for k in roster), "Dropped separate cohort")
    require(all(revised[k] == original[k] for k in fixed), "Increased flagged exposure")
    require(labels(k for keys in history for k in keys) == labels(k for keys in scenario for k in keys),
            "Class redistribution")
    before, after = [], []
    for row, prior, now, approved in zip(rows, history, scenario, quality, strict=True):
        require(now <= approved and bool(prior) == bool(now) and now & fixed == prior & fixed, "Eligibility changed")
        before.append(row.budget(prior))
        after.append(row.budget(now))
        if strict:
            require(before[-1] == after[-1] and labels(prior) == labels(now), "Step-wise schedule changed")
    require(Counter(before) == Counter(after), "Joint K/S distribution")
    return dict(step_delta=sum(x != y for x, y in zip(before, after, strict=True)),
                edited_steps=sum(x != y for x, y in zip(history, scenario, strict=True)),
                added=sum(len(y - x) for x, y in zip(history, scenario, strict=True)),
                order_sha256=digest(after), joint_sha256=digest(sorted(after)))
