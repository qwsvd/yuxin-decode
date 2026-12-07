"""Greedy verification. The last emitted token always stays outside the cache."""

from time import perf_counter


class Lookup:
    """Incremental suffix index. Only index occurrences with a known successor."""

    def __init__(self, order=6):
        self.order, self.index, self.seen = order, {}, 0

    def propose(self, seq, limit):
        while self.seen < len(seq) - 1:
            self.seen += 1
            for n in range(1, min(self.order, self.seen) + 1):
                self.index[tuple(seq[self.seen - n : self.seen])] = self.seen
        for n in range(min(len(seq), self.order), 0, -1):
            i = self.index.get(tuple(seq[-n:]))
            if i is not None:
                return n, seq[i : i + limit]
        return 0, []


class Yuxin:
    """Estimate committed tokens per millisecond for each feasible width."""

    def __init__(self, limit):
        self.cost = [None] * (limit + 1)
        self.stats = {}
        self.round = 0

    def choose(self, match, size):
        self.round += 1
        if not size or self.round % 12 == 0:
            return size
        base = self.cost[0] or next(
            (x / (1 + 0.12 * i) for i, x in enumerate(self.cost) if x), 1
        )
        expected, scores = 1, []
        for k in range(size + 1):
            if k:
                hits, total = self.stats.get((min(match, 3), k), (0, 0))
                expected += (hits + 2 * 0.75**k) / (total + 2)
            scores.append(expected / (self.cost[k] or base * (1 + 0.12 * k)))
        return max(range(size + 1), key=scores.__getitem__)

    def observe(self, match, size, accepted, ms):
        old = self.cost[size]
        self.cost[size] = ms if old is None else 0.7 * old + 0.3 * ms
        for k in range(1, size + 1):
            key = min(match, 3), k
            hits, total = self.stats.get(key, (0, 0))
            self.stats[key] = hits + int(accepted >= k), total + 1


def generate(model, prompt, budget, mode="yuxin", width=8, stops=(151643, 151645)):
    if mode not in ("greedy", "fixed", "yuxin") or min(width, budget) < 1 or not prompt:
        raise ValueError("Invalid decoding parameters")
    model.rewind(0)
    seq, events = list(prompt), []
    lookup, policy = Lookup(), Yuxin(width)
    start = perf_counter()
    first = model.predict(seq, last=True)[0]
    seq.append(first)
    prefill = (perf_counter() - start) * 1000
    while len(seq) - len(prompt) < budget and seq[-1] not in stops:
        remaining = budget - len(seq) + len(prompt)
        match, draft = (
            (0, [])
            if mode == "greedy"
            else lookup.propose(seq, min(width, remaining - 1))
        )
        if mode == "yuxin":
            draft = draft[: policy.choose(match, len(draft))]
        before = model.pos
        tick = perf_counter()
        predicted = model.predict([seq[-1]] + draft)
        accepted = 0
        while accepted < len(draft) and draft[accepted] == predicted[accepted]:
            accepted += 1
            if draft[accepted - 1] in stops:
                break
        terminal = bool(accepted and draft[accepted - 1] in stops)
        emitted = draft[:accepted] + ([] if terminal else [predicted[accepted]])
        # Discard the rejected suffix. Even at EOS leave the final token pending.
        model.rewind(before + len(emitted))
        ms = (perf_counter() - tick) * 1000
        if mode == "yuxin":
            policy.observe(match, len(draft), accepted, ms)
        seq.extend(emitted)
        events.append(
            {
                "match": match,
                "draft": draft,
                "accepted": accepted,
                "emit": emitted,
                "before": before,
                "after": model.pos,
                "ms": round(ms, 4),
            }
        )
    return {
        "ids": seq[len(prompt) :],
        "events": events,
        "prefill_ms": prefill,
        "total_ms": (perf_counter() - start) * 1000,
    }
