"""Standalone exact enumeration of Wikipedia release predictions and test outcomes.

Only standard-library code, the pinned public annotation files and the frozen
forecasts are used. No worker identifiers or comment content leave this process.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import json
from math import comb, exp, fsum
from pathlib import Path


INPUTS = {
    'attack_annotated_comments.tsv': '35348ef473842424f78bee54e83125064eddfbc250ebe49b4258a462a2509126',
    'attack_annotations.tsv': 'eb97decf252083d359273fe358d7b212614ead2119310c10601fd575fb91b5cf',
}
PREDICTION_SHA256 = '39a840e2df3c189a9cb2c80017d9e51b96d168e44327d838277690da52541b54'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, expected):
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == expected,
                f'Unrecognized input: {path.name}')


@lru_cache(maxsize=None)
def external(person):
    key = f'reserved-worker:{person}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % 3 == 0


def roster(public):
    meta = {}
    with (public/'attack_annotated_comments.tsv').open('rb') as f:
        next(f)
        for row in f:
            cells = row.rstrip(b'\r\n').split(b'\t')
            tag = int(cells[0])
            require(tag not in meta, 'Repeated revision')
            if cells[-1] in (b'train', b'test'):
                meta[tag] = (cells[-1].decode(), cells[-2].decode())
    return meta


def read_counts(public, meta, masked):
    """The masked pass replaces all reserved payloads before parsing directions."""
    seen = defaultdict(set)
    total, yes, outside = Counter(), Counter(), Counter()
    target_votes = Counter()
    with (public/'attack_annotations.tsv').open('rb') as stream:
        next(stream)
        for line in stream:
            comment, worker, payload = line.split(b'\t', 2)
            item, person = int(comment), int(worker)
            if item not in meta:
                continue
            require(person not in seen[item], 'Repeated worker')
            seen[item].add(person)
            if masked and external(person):
                payload = b'NO_BALLOT'
            if external(person):
                outside[item] += 1
                if masked or meta[item][0] == 'train':
                    continue
                record = target_votes
            else:
                total[item] += 1
                record = yes
            direction = float(payload.split(b'\t')[-1])
            require(direction in (0, 1), 'Nonbinary direction')
            record[item] += int(direction)
    digest = hashlib.sha256()
    rows = defaultdict(Counter)
    for split in ('train', 'test'):
        for item in sorted(meta):
            part, sample = meta[item]
            n, y, h = total[item], yes[item], outside[item]
            if split != part or n < 5 or h < 2:
                continue
            record = dict(item=str(item), split=part, sample=sample, n=n, yes=y, held_n=h)
            digest.update((json.dumps(record, separators=(',', ':')) + '\n').encode())
            if split == 'train' or masked:
                rows[split, sample][n, y, h] += 1
            else:
                require(item in target_votes, 'Missing reserved votes')
                rows[split, sample][n, y, h, target_votes[item]] += 1
    return digest.hexdigest(), rows


def draws(n, yes, size):
    denom = comb(n, size)
    for k in range(max(0, size - n + yes), min(size, yes) + 1):
        yield k, Q(comb(yes, k) * comb(n - yes, size - k), denom)


@lru_cache(maxsize=None)
def first_votes(n, y, hidden):
    """Reveal 5-hidden votes first, retaining any strict irreversible winner."""
    width = 5 - hidden
    # Elements are (winning direction, probability of acceptance and this
    # winner, conditional distribution of the number of opposing hidden votes).
    events = []
    for k, p in draws(n, y, width):
        if max(k, width - k) < 3:
            continue
        winner = int(k >= 3)
        opposite = n - width - (y - k) if winner else y - k
        events.append((winner, p, dict(draws(n - width, opposite, hidden))))
    return events


@lru_cache(maxsize=None)
def margin_law(n, y):
    # Start with two votes and add three from those remaining. Do not use
    # the one-shot 5-vote likelihood in the original forecasting program.
    q = [Q(0)] * 3
    for k, a in draws(n, y, 2):
        for j, b in draws(n-2, y-k, 3):
            q[min(k+j, 5-k-j)] += a*b
    return q


def mixture(freq):
    counts = Counter()
    for (n, y, *_), amount in freq.items():
        counts[n, y] += amount
    q = [sum(weight*margin_law(n, y)[j] for (n, y), weight in counts.items())/counts.total()
         for j in range(3)]
    require(sum(q) == 1, 'Panel mass does not sum to one')
    return q


def root_beta(q):
    # Derivative of the logarithm of the rising-factorial likelihood.
    def score(a):
        den = fsum(2/(2*a+i) for i in range(5))
        return fsum(float(w)*fsum(1/(a+i) for k in (j, 5-j) for i in range(k))
                    for j, w in enumerate(q)) - den
    left, right = exp(-9), exp(10)
    require(score(left)>0>score(right), 'Training likelihood not bracketed')
    for _ in range(80):
        mid = (left + right) / 2
        if score(mid) > 0:
            left = mid
        else:
            right = mid
    return (left + right)/2


def paired_comparators(q, a):
    """Compute the three outcomes by enumerating ordered label draws."""
    results = {}
    for name in ('winner','raw_share','without_replacement','fitted_beta'):
        probs = [0., 0., 0.]
        for j, w in enumerate(q):
            if name == 'winner':
                probs[0] += float(w)
                continue
            delta = {'raw_share':0, 'without_replacement':-1, 'fitted_beta':1}[name]
            prior = a if delta == 1 else 0.
            mass = [5-j+prior, j+prior]
            for k in (0, 1):
                for ell in (0, 1):
                    weight = mass[k]/sum(mass)
                    weight *= (mass[ell]+delta*(k == ell))/(sum(mass)+delta)
                    probs[k+ell] += float(w)*weight
        require(abs(sum(probs)-1)<1e-12, 'Comparator mass mismatch')
        results[name] = probs
    return results


def exact(freq, hidden, q):
    forecast = [Q(0)]*(hidden+1)
    actual = [Q(0)]*(hidden+1)
    for (n, y, h, v), weight in freq.items():
        for winner, mass, predicted in first_votes(n, y, hidden):
            for j, p in predicted.items():
                forecast[j] += weight*mass*p
            for j, p in draws(h, h-v if winner else v, hidden):
                actual[j] += weight*mass*p
    norm = sum(forecast)
    require(norm == sum(actual), 'Outcome and forecast mass mismatch')
    coverage = norm / freq.total()
    if hidden == 2:
        check = [q[0], Q(2, 5)*q[1], Q(1, 10)*q[2]]
    else:
        check = [q[0]+Q(4, 5)*q[1], Q(1, 5)*q[1]+Q(2, 5)*q[2]]
    require(check == [x/freq.total() for x in forecast], 'Core and decoder disagree')
    return float(coverage), [float(x/norm) for x in forecast], [float(x/norm) for x in actual]


def gap(a,b):
    return max(abs(x-y) for x,y in zip(a,b,strict=True))


def cohort(train, test, ref):
    q = mixture(test)
    a = root_beta(mixture(train))
    d, forecast, actual = exact(test, 2, q)
    d1, single, held = exact(test, 1, q)
    forecasts = {'hidden_two':forecast, **paired_comparators(forecast, a)}
    held_n = sum(h*w for (_, _, h, _), w in test.items())
    require((train.total(), test.total(), held_n) ==
            (ref['fit'], ref['test'], ref['reserved_ballots']), 'Wrong study cohort')
    err = max(abs(d-ref['coverage']), abs(d1-ref['one_coverage']),
              abs(single[0]-ref['one_support']), gap(q, ref['histogram']),
              *(gap(v,ref['predictions'][k]) for k,v in forecasts.items() if k!='fitted_beta'))
    err_fit = gap(forecasts['fitted_beta'],ref['predictions']['fitted_beta'])
    require(err < 1e-11, 'Non-fitted forecast does not reproduce')
    require(abs(a-ref['a'])<1e-6 and err_fit < 1e-6, 'Fitted comparator does not reproduce')
    tv = {k:0.5*fsum(abs(x-y) for x,y in zip(v,actual,strict=True))
          for k,v in forecasts.items()}
    require(all(abs(x-gap(forecasts[k],actual))<1e-12 for k,x in tv.items()),'TV check failed')
    return {'train':train.total(), 'test':test.total(), 'reserved_votes':held_n,
            'coverage':d, 'predictions':forecasts, 'observed':actual,
            'tv':tv, 'one_coverage':d1, 'one_support':single[0],
            'one_observed':held[0], 'one_signed_error':single[0]-held[0],
            'beta_shape':a, 'beta_shape_gap':abs(a-ref['a']),
            'max_forecast_gap_excluding_fit':float(err),
            'max_fitted_prediction_gap':err_fit}


def run(public, seal):
    for name, digest in INPUTS.items():
        verify(public/name, digest)
    verify(seal, PREDICTION_SHA256)
    ref = json.loads(seal.read_text())
    meta = roster(public)
    masked, _ = read_counts(public, meta, True)
    require(masked == ref['source_sha256'], 'Masked source digest does not match')
    clear, rows = read_counts(public, meta, False)
    require(masked == clear, 'Outcome masking changed the source digest')
    groups = {}
    for sample, frozen in ref['cohorts'].items():
        def pick(split):
            if sample == 'all':
                return rows[split,'random'] + rows[split,'blocked']
            return rows[split,sample]
        groups[sample] = cohort(pick('train'),pick('test'),frozen)
    return {
        'scope':'Independent standard-library point checks from two raw Wikimedia files. '
                'No original estimation modules, processed outcomes or bootstrap replicates are used.',
        'method':'Enumerate strict winners among the first three or four source voters, '
                 'then count hidden dissenters and distinct outside dissenters separately. '
                 'Exact rational checks cover all acceptance and hidden-vote masses. '
                 'The beta-binomial fit uses a bisection of the training likelihood derivative.',
        'input_sha256':INPUTS, 'prediction_sha256':PREDICTION_SHA256,
        'masked_source_sha256':masked, 'unmasked_source_sha256':clear,
        'sealed_source_sha256':ref['source_sha256'],
        'reserved_payloads_masked_without_source_change':masked==clear==ref['source_sha256'],
        'categories':['both support','split','both oppose'],
        'cohorts':groups,
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--public',required=True,type=Path)
    p.add_argument('--predictions',type=Path,default=Path('results/wiki_predictions.json'))
    p.add_argument('--out',required=True,type=Path)
    args = p.parse_args()
    result = run(args.public,args.predictions)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for group,rep in result['cohorts'].items():
        print(group,rep['test'],rep['tv'],rep['one_signed_error'])
