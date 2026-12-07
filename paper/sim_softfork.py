"""Zero-delay, all-blue model of a coinbase soft fork under partial enforcement.

Idealisation (not Kaspa itself): blocks arrive one at a time and every miner sees the whole DAG
(zero delay); every block is blue, so blue work = |past| + 1; mergeset and parent limits, merge
depth and finality are ignored. A block is mined by an enforcing miner with probability alpha.
Non-enforcing blocks never carry a valid root.

Enforcing nodes: sink search as in rusty-kaspa 68cf8a5 processor.rs L982-1040: pop the tip of
highest (blue work, tie-break); if it is chain-valid it is the sink and the rest of the heap are
merge candidates; otherwise push its parents that are not in the past of a heap block. A block is
chain-valid iff it is compliant and its selected parent is chain-valid (processor.rs L424-432).
Non-enforcing nodes: sink = heaviest tip. Parents = sink + candidates (enforcing) or all tips.
"""
import heapq, random, sys, statistics

def run(alpha, n, seed, cap_suffix=400):
    rnd = random.Random(seed)
    past = [0]; bw = [1]; tb = [rnd.random()]; par = [[]]; valid = [True]
    tips = {0}
    key = lambda b: (bw[b], tb[b])
    def sp(b): return max(par[b], key=key)
    def up_sink():
        heap = [(-bw[t], -tb[t], t) for t in tips]; heapq.heapify(heap); inheap = set(tips)
        while True:
            _, _, c = heapq.heappop(heap); inheap.discard(c)
            if valid[c]:
                return c, [h[2] for h in heap]
            for p in par[c]:
                if p in inheap: continue
                if any((past[h] >> p) & 1 for h in inheap): continue
                heapq.heappush(heap, (-bw[p], -tb[p], p)); inheap.add(p)
    def chain(b, depth):
        s = set()
        while b is not None and depth > 0:
            s.add(b); b = sp(b) if par[b] else None; depth -= 1
        return s
    dis = 0; ep_start = None; episodes = []; depths = []; max_suffix = 0; diverged = False
    prev_nu = 0
    for i in range(1, n + 1):
        enforcing = rnd.random() < alpha
        if enforcing:
            s, c = up_sink(); ps = [s] + c
        else:
            ps = list(tips)
        p_all = 0
        for p in ps: p_all |= past[p] | (1 << p)
        past.append(p_all); bw.append(p_all.bit_count() + 1); tb.append(rnd.random()); par.append(ps)
        valid.append(enforcing and valid[max(ps, key=key)])
        tips.difference_update(ps); tips.add(i)
        s_nu = max(tips, key=key); s_up, _ = up_sink()
        # non-compliant suffix of the non-enforcing selected chain
        b, suf = s_nu, 0
        while not valid[b]: suf += 1; b = sp(b)
        max_suffix = max(max_suffix, suf)
        if s_nu != s_up:
            dis += 1
            if ep_start is None: ep_start = i
        elif ep_start is not None:
            episodes.append(i - ep_start)
            newc = chain(s_nu, 10 * (i - ep_start) + 50)
            b, d = prev_nu, 0
            while b not in newc: d += 1; b = sp(b)
            depths.append(d); ep_start = None
        prev_nu = s_nu
        if suf > cap_suffix: diverged = True; break
    return dict(alpha=alpha, blocks=i, frac_dis=dis / i, episodes=len(episodes),
                ep_mean=statistics.mean(episodes) if episodes else 0,
                ep_max=max(episodes) if episodes else 0,
                depth_mean=statistics.mean(depths) if depths else 0,
                depth_max=max(depths) if depths else 0,
                depth_p99=sorted(depths)[int(0.99 * (len(depths) - 1))] if depths else 0,
                ep_over_k=sum(e > 124 for e in episodes), max_suffix=max_suffix, diverged=diverged)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    alphas = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.67, 0.75, 0.9, 0.99]
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for a in alphas:
      for sd in range(1, seeds + 1):
        r = run(a, n, seed=sd)
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
