"""Allow PPAT Eq. 23 to acquire its proxy at a variable number of votes."""
from collections import Counter
import numpy as np
from .price_phase2 import K, R, NUM

# Encode (lead threshold, proxy cap) as 100*threshold + cap.
ADAPTIVE = tuple(100*d + k for d in (2, 3, 4, 5) for k in (4, 6, 8, 10, 12, 16, 20, 24) if d < k)


def prefixes(G, Y, T, keys):
    """Stop once the plurality lead reaches d and the runner-up has <3 votes."""
    n = len(G)
    rows = np.arange(n)
    lead, second, c, w, cost = np.zeros((5, n), dtype=np.int64)
    leader = np.full(n, -2)
    votes = np.zeros((n, 65), np.uint8)
    grade = np.zeros((n, 130), np.uint8)
    stop = {d: np.zeros((3, n), dtype=np.int64) for d in sorted({key//100 for key in keys})}
    for j in range(max(x%100 for x in keys)):
        a, g = G[:, j], Y[:, j]
        votes[rows, a] += 1
        cnt = np.where(a >= 0, votes[rows, a], 0)
        other = a != leader
        np.maximum(second, np.minimum(cnt, lead), out=second, where=other)
        leader[cnt > lead] = a[cnt > lead]
        np.maximum(lead, cnt, out=lead)
        col = np.where(a < 0, 129, a+65*g)
        grade[rows, col] += 1
        v = np.where(a >= 0, grade[rows, col], 0)
        np.maximum(c, v, out=c, where=g)
        np.maximum(w, v, out=w, where=~g)
        cost += T[:, j]
        group = c*(K+1)+w
        for d, state in stop.items():
            mask = (state[0] == 0) & (lead-second >= d) & (second < 3)
            state[0, mask] = j+1
            state[1, mask] = group[mask]
            state[2, mask] = cost[mask]
            key = 100*d+j+1
            if key in keys:
                # Stratify a threshold exit separately from an unresolved prefix.
                hit = state[0] > 0
                yield key, np.where(hit, state[1]+NUM, group), np.where(hit, state[2], cost)


def features(g, y, t, ans, rng, keys):
    n = len(g)
    idx = rng.permuted(np.broadcast_to(np.arange(K, dtype=np.int32), (n, R, K)), axis=2)
    def get(a):
        return np.take_along_axis(a[:, None, :], idx, axis=2).reshape(n*R, K)
    total = np.repeat(t.sum(axis=1), R)
    z = np.repeat(ans, R)
    for key, a, b in prefixes(get(g), get(y), get(t), keys):
        yield key, a, z, b, total-b


def test():
    """Independent dictionary replay including missing slots and grade collisions."""
    rng = np.random.default_rng(18051)
    G = rng.integers(-1, 9, size=(256, K))
    G[:8] = -1
    G[8:16] = 63
    Y = (rng.random(G.shape) < .5) & (G >= 0)
    T = rng.integers(1, 100, size=G.shape)
    checks = 0
    for key, f, b in prefixes(G, Y, T, ADAPTIVE):
        d, k = divmod(key, 100)
        for i in range(len(G)):
            classes = Counter()
            grades = [Counter(), Counter()]
            bill = 0
            hit = False
            for j in range(k):
                bill += T[i, j]
                a = G[i, j]
                if a < 0:
                    continue
                classes[a] += 1
                grades[int(Y[i, j])][a] += 1
                first, second = (sorted(classes.values(), reverse=True)+[0])[:2]
                if first-second >= d and second < 3:
                    hit = True
                    break
            w, c = (max(v.values(), default=0) for v in grades)
            assert f[i] == c*(K+1)+w+NUM*hit and b[i] == bill
            checks += 1
    return checks
