"""Validate the group recall bounds exactly against enumerated small integer examples."""
from itertools import combinations_with_replacement, product
from math import isclose
from distribution import bounds, require


def main():
    checks = 0
    for n in range(1, 6):
        for sizes in combinations_with_replacement(range(1, 5), n):
            bins = sorted(sizes, reverse=True)
            solutions = [[] for _ in range(1 + sum(bins))]
            for allocation in product(*(range(k + 1) for k in bins)):
                score = sum(t/k for t, k in zip(allocation, bins)) / n
                fn_max_group = bins[0] - allocation[0]
                fn_remaining = sum(bins) - sum(allocation) - fn_max_group
                solutions[sum(allocation)].append((score, allocation.count(0), fn_max_group, fn_remaining))
            for tp, feasible in enumerate(solutions):
                result = bounds(bins, tp)
                names = ("equal_weight_recall", "completely_missed_units", "max_unit_fn", "other_units_fn")
                for name, values in zip(names, zip(*feasible)):
                    require(isclose(result[name+"_min"], min(values)) and isclose(result[name+"_max"], max(values)),
                            f"Incorrect {name} for sizes={bins}, TP={tp}")
                checks += 1
    print(f"Verified {checks} group-size and TP combinations by exhaustive assignment.")


if __name__ == "__main__":
    main()
