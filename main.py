import os
from bisect import bisect_right


def capacity_dp(items, capacity):
    """DP over weight, after discarding dominated copies in dense batches.

    Every feasible selection uses at most capacity // weight copies of that
    weight. Exchanging them for the same number of highest-value copies
    preserves weight and can only increase value. Skipping the sort on sparse
    batches avoids paying for grouping when few copies are likely to drop.
    """
    if len(items) > capacity:
        buckets = {}
        for weight, value in items:
            buckets.setdefault(weight, []).append(value)
        items = [(weight, value) for weight, values in buckets.items()
                 for value in sorted(values, reverse=True)[:capacity // weight]]
    best = [0] * (capacity + 1)
    for weight, value in items:
        for limit in range(capacity, weight - 1, -1):
            candidate = best[limit - weight] + value
            if candidate > best[limit]:
                best[limit] = candidate
    return best[capacity]


def value_dp(items, capacity, total):
    lightest = [0] + [capacity + 1] * total
    reached = 0
    for weight, value in items:
        reached += value
        for target in range(reached, value - 1, -1):
            candidate = lightest[target - value] + weight
            if candidate < lightest[target]:
                lightest[target] = candidate
    return next(v for v in range(total, -1, -1) if lightest[v] <= capacity)


def subsets(items, capacity):
    states = {0: 0}
    for weight, value in items:
        # The shifted states have distinct weights. Read the previous layer
        # before merging so each item can be selected at most once.
        additions = {w + weight: v + value for w, v in states.items()
                     if w + weight <= capacity and v + value > states.get(w + weight, -1)}
        states.update(additions)
    return states.items()


def meet_in_middle(items, capacity):
    middle = len(items) // 2
    weights, values = [], []
    for w, v in sorted(subsets(items[:middle], capacity)):
        if not values or v > values[-1]:
            weights.append(w)
            values.append(v)
    return max(v + values[bisect_right(weights, capacity - w) - 1]
               for w, v in subsets(items[middle:], capacity))


def optimum(items, capacity):
    total = sum(value for _, value in items)
    if sum(weight for weight, _ in items) <= capacity:
        return total
    if len(items) * min(capacity, total) <= 2_000_000:
        if capacity <= total:
            return capacity_dp(items, capacity)
        return value_dp(items, capacity, total)
    return meet_in_middle(items, capacity)


def solve(data):
    numbers = iter(map(int, data.split()))
    answers = []
    for _ in range(next(numbers)):
        count, capacity = next(numbers), next(numbers)
        items = []
        for _ in range(count):
            weight, value = next(numbers), next(numbers)
            if weight <= capacity and value:
                items.append((weight, value))
        answers.append(str(optimum(items, capacity)))
    return ('\n'.join(answers) + '\n').encode()


if __name__ == '__main__':
    for name in os.listdir('/input'):
        if name.endswith('.in'):
            with open('/input/' + name, 'rb') as src:
                result = solve(src.read())
            with open('/output/' + name[:-3] + '.out', 'wb') as dst:
                dst.write(result)
