"""Validate the two-port finite-batch term with an exact hitting-time recursion."""

import argparse
import json
from fractions import Fraction
from math import comb

from latency_paths import ROOT


def validate(scale):
    folder = ROOT/'results/assessment'
    if scale == 'full':
        assert json.loads((folder/'smoke/completion_fluctuations.json').read_bytes())['checked']
    largest = 64 if scale == 'full' else 4
    previous = [Fraction(2*quota) for quota in range(largest+1)]
    rows = []
    for first in range(1,largest+1):
        current = [Fraction(2*first)]
        for second in range(1,largest+1):
            current.append(1+(previous[second]+current[-1])/2)
        diagonal = 2*first+Fraction(2*first*comb(2*first,first),4**first)
        assert current[first] == diagonal
        rows.append(dict(quota=first,mean=str(diagonal),remainder=float(diagonal-2*first)))
        previous = current
    (folder/scale/'completion_fluctuations.json').write_text(json.dumps(dict(checked=True,rows=rows),indent=1)+'\n',encoding='utf-8')
    print(scale,largest,'exact diagonal checks')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('scale',choices=('smoke','full')); validate(parser.parse_args().scale)
