"""Within-prompt batch overshoot on PRICE, keeping all decisions fixed.

From the repository root, after price_transfer and upstream data preparation:
    NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      python3 -B -m maj.price_batch --cache ../exp_idea4_gp_condorcet/data --offline

All simulations are conditional on the released slots. No model runs here.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from numba import njit
import numpy as np
import pyarrow as pa

from . import check_upstream, price_transfer as price
from .evaluate import ROOT
from .open_baseline import Engine
from .price_checks import inputs

K, TRIALS, SEED = 32, 256, 4795201
BATCH = (1, 4, 8, 16, 32)
METHODS = ('combined', 'asc90', 'asc95', 'f2r', 'full')
BLOCK = 500


def compact(labels):
    """Map any nonnegative class IDs to per-prompt indices before array access."""
    remapped = np.full(labels.shape, -1, dtype=np.int8)
    for i, row in enumerate(labels):
        valid = row >= 0
        _, remapped[i, valid] = np.unique(row[valid], return_inverse=True)
    assert np.all((remapped >= 0) == (labels >= 0)) and remapped.max() < K
    return remapped


def thresholds(engine):
    """Obtain all ASC decisions from the digest-verified upstream code."""
    table = np.zeros((2, K+1, K+1), dtype=bool)
    for j, name in enumerate(METHODS[1:3]):
        for top in range(1, K+1):
            for runner in range(min(top, K-top)+1):
                votes = ['v']*top+['w']*runner
                table[j,top,runner] = engine.adaptive[name].should_stop(votes)
    return table


@njit
def stops(g, y, order, asc):
    """Return the number of observations used by each decision, not the bill."""
    freq = np.zeros(32, dtype=np.int8)
    top = runner = 0
    any_correct = False
    end = np.full(5, 32, dtype=np.int64)
    for step in range(31):
        r = order[step]
        n = step+1
        any_correct = any_correct or y[r]
        label = g[r]
        if label >= 0:
            freq[label] += 1
            v = freq[label]
            if v > top:
                top = v
            elif v > runner:
                runner = v
            if v == 2 and end[3] == 32:
                end[3] = n
            if end[1] == 32 and asc[0, top, runner]:
                end[1] = n
            if end[2] == 32 and asc[1, top, runner]:
                end[2] = n
            if n <= 16 and end[0] == 32 and top-runner >= 3 and runner < 3:
                end[0] = n
        if n == 16 and not any_correct and end[0] == 32:
            end[0] = n
    return end


@njit
def charge(cost, order, end, batches, out):
    # Each started wave finishes. Include every paid slot, but do not let
    # surplus observations change the stop or the completion correction.
    for b in range(len(batches)):
        width = batches[b]
        tokens = padded = 0
        for start in range(0, 32, width):
            longest = 0
            for j in range(start, start+width):
                t = cost[order[j]]
                tokens += t
                longest = max(longest, t)
            padded += width*longest
            for method in range(len(end)):
                if start < end[method] <= start+width:
                    out[b,method,0] += tokens
                    out[b,method,1] += padded
                    out[b,method,2] += start+width


@njit
def accumulate(g, y, fees, orders, asc, batches):
    out = np.zeros((orders.shape[1], len(batches), 5, 3), dtype=np.int64)
    for i in range(len(g)):
        for draw in range(orders.shape[1]):
            order = orders[i,draw]
            end = stops(g[i], y[i], order, asc)
            charge(fees[i], order, end, batches, out[draw])
    return out


def parity(engine, labels, g, y, fees, orders, asc):
    checks = 0
    for i in (0, 11, 233, len(g)-1):
        for order in (orders[i,0], orders[i,-1]):
            rows = [(int(labels[i,k]), int(y[i,k]), int(fees[i,k])) for k in order]
            end = stops(g[i], y[i], order, asc)
            out = np.zeros((len(BATCH), len(METHODS), 3), dtype=np.int64)
            charge(fees[i], order, end, np.asarray(BATCH), out)
            for m, name in enumerate(METHODS):
                real = engine.run(name, iter(rows).__next__)
                assert real.calls == end[m] and real.tokens == out[0,m,0]
                for j, width in enumerate(BATCH):
                    past = ((real.calls-1)//width+1)*width
                    lengths = [x[2] for x in rows[:past]]
                    pad = width*sum(max(lengths[k:k+width]) for k in range(0, past, width))
                    assert out[j,m].tolist() == [sum(lengths), pad, past]
                checks += 1
    return checks


def ratio(sample, baseline):
    # Delta-method MCSE for the ratio of expected totals, not the expectation
    # of per-prompt ratios. The denominator varies for padded positions.
    cost = sample.mean()/baseline.mean()
    err = (sample-cost*baseline).std(ddof=1)/np.sqrt(len(sample))/baseline.mean()
    return float(100*(1-cost)), float(100*err)


def report(amount, source, count):
    assert np.all(amount[:,0,:,0] == amount[:,0,:,1])
    assert np.all(amount[:,-1] == amount[:,-1,-1:, :])
    assert np.all(amount[:,:, -1,0] == sum(s['full_tokens'] for s in source))
    assert np.all(amount[:,:,:,1] >= amount[:,:,:,0])
    assert np.all(amount[:,:,:,0] <= amount[:,:, -1:,0])
    assert np.all(amount[:,:,:,1] <= amount[:,:, -1:,1])
    assert np.all(np.diff(amount[:,:,:,0], axis=1) >= 0)
    assert np.all(np.diff(amount[:,:,:,2], axis=1) >= 0)
    output = {}
    for b, width in enumerate(BATCH):
        base = amount[:,b,-1,:]
        item = output[str(width)] = dict(full_tokens=int(base[0,0]),
                    mean_full_padded_positions=float(base[:,1].mean()), methods={})
        for m, name in enumerate(METHODS[:-1]):
            tokens, padded, calls = amount[:,b,m,:].T
            save, se = ratio(tokens,base[:,0])
            pad_save, pad_se = ratio(padded,base[:,1])
            rec = item['methods'][name] = dict(
                generated_saving_pct=save, generated_mcse_pp=se,
                padded_saving_pct=pad_save, padded_mcse_pp=pad_se,
                mean_billed_slots=float(calls.mean()/count))
            if width == 1:
                exact = sum(s['full_tokens']*s['methods'][name]['saving_pct'] for s in source)/base[0,0]
                diff = float(abs(save-exact))
                assert diff <= 6*se+1.e-9, (name, exact, save, se)
                rec.update(exact_generated_saving_pct=float(exact), abs_gap_pp=diff)
            if width == K:
                assert save == pad_save == 0. and rec['mean_billed_slots'] == K
    return output


def run(args):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    raw = args.reference.read_bytes()
    ref = json.loads(raw)
    loc, files = price.paths(args)
    ids, split = price.indices(loc)
    assert split == ref['split'] and files == ref['files']
    ids = ids[1000:]
    assert len(ids) == 6000 and split['block_size'] == BLOCK
    engine = Engine(data=args.data, cache=args.cache, offline=args.offline)
    asc = thresholds(engine)
    out = dict(scope='Within-prompt waves, original PRICE holdout slots 1-32. Random preassigned '
               'order. Decisions and corrections ignore paid surplus. Padded positions are a proxy, '
               'not measured latency or FLOPs. MCSE covers order randomization only.',
               price_sha256=sha256(raw).hexdigest(), asc=check_upstream.asc_data.REV,
               f2r=check_upstream.REV, seed=SEED, trials_per_panel=TRIALS,
               batches=BATCH, panels_per_model=len(ids), models={})
    for model in ('qwen','llama'):
        # Reuse each random permutation across methods, widths and both models.
        rng = np.random.default_rng(SEED)
        labels, y, fees, _ = inputs(loc[model],ids)
        labels, y, fees = (np.ascontiguousarray(a[:,:K]) for a in (labels,y,fees))
        assert np.all(labels >= -1) and not y[labels < 0].any() and fees.min() > 0
        g = compact(labels)
        original = ref['models'][model]['blocks']['original0']
        sums = []
        blocks = []
        traces = 0
        for i, cell in enumerate(original['cells']):
            ix = slice(i*BLOCK, (i+1)*BLOCK)
            repeated = np.broadcast_to(np.arange(K,dtype=np.uint8), (BLOCK,TRIALS,K))
            orders = rng.permuted(repeated, axis=2)
            traces += parity(engine,labels[ix],g[ix],y[ix],fees[ix],orders,asc)
            nums = accumulate(g[ix],y[ix],fees[ix],orders,asc,np.asarray(BATCH))
            blocks.append(report(nums, [cell], BLOCK))
            sums.append(nums)
        totals = report(sum(sums), original['cells'], len(ids))
        out['models'][model] = dict(large_label_slots=int((labels>=K).sum()), trace_checks=traces,
            exact_score_rms_pp={k:original['summary'][k]['rms_pp'] for k in METHODS[:-1]},
            aggregated=totals, blocks=blocks)
        print(model, traces, 'trace checks', flush=True)
        for b, body in totals.items():
            print(b, [(k,round(v['generated_saving_pct'],3),round(v['padded_saving_pct'],3))
                      for k,v in body['methods'].items()], flush=True)
    return out


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path)
    p.add_argument('--data', type=Path, default=ROOT/'data/maj')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--reference', type=Path, default=ROOT/'results/maj/price_transfer.json')
    p.add_argument('--out', type=Path, default=ROOT/'results/maj/price_batch.json')
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    opts = p.parse_args()
    result = run(opts)
    opts.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
