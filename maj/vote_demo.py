"""Demonstrate a streaming rule on small, synthetic 32-slot pools.
Run python3 -B -m maj.vote_demo. The scoring callback sees only paid rows.
"""
from random import Random
from .screen import run, design

def main():
    rng=Random(81971)
    for votes in (17,15):
        pool=[(0,1,20)]*votes+[(1,0,30)]*(32-votes)
        panel=design(*zip(*pool),16,'combined')
        print(f'{votes} correct votes, {32-votes} incorrect votes')
        print(f'Full target {float(panel.target):.3f}, expected raw {float(panel.target+panel.bias):.3f}, '
              f'expected adjusted {float(panel.target):.3f}, expected reads {float(panel.calls):.2f}')
        for _ in range(3):
            order=rng.sample(pool,len(pool))
            stream=iter(order)
            value,reads,paid,early=run(stream.__next__)
            assert len(list(stream))==32-reads
            assert paid==sum(row[2] for row in order[:reads])
            raw=value if early else float(panel.target)
            print(f'  Paid {reads} slots, {paid} tokens. Raw {raw:.3f}, adjusted {value:.3f}.')

if __name__=='__main__':
    main()
