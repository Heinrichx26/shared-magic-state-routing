"""Compare pairings under distance budgets and reconstruct held-out totals."""

import argparse
import json
from collections import Counter
from fractions import Fraction

from recording_choice import as_masks, compress_banks, geometric_distance, optimum, topology
from telemetry_study import ROOT
import gzip


def remaining_service(row, banks):
    return sum(optimum(tuple(map(tuple, item['flats'])), compress_banks(dict(item['counts']), banks))
               for item in row['strata'])


def summarize(scale):
    directory = ROOT / 'results/assessment' / scale
    if scale == 'full':
        assert json.loads((directory.parent / 'smoke/recording_audit.json').read_bytes())['complete']
    cases = json.loads((directory / 'recording_choice.json').read_bytes())['cases']
    metrics = 'individual listed nearest static cap_listed cap_nearest selected transfer synchronized'.split()
    totals = Counter()
    paired = Counter()
    groups = []
    for case in cases:
        options = case['candidates']
        score = list(map(Fraction, case['calibration_scores']))
        distance = [geometric_distance(option, case['coordinates']) for option in options]
        assert len(options) == len(score) == 105 and case['circuit'] not in case['transfer_training']
        permitted = {}
        first = case['rows'][0]
        name = f'{case["circuit"]}_{case["mode"]}_{first["seed"]}.trace.gz'
        trace, = (ROOT / 'results/assessment/full').glob('*/' + name)
        assert not topology(gzip.decompress(trace.read_bytes()).decode())[-1].get(1)
        empty_graph = tuple(map(tuple, first['strata'][0]['flats']))
        fair = dict.fromkeys(range(256), 1)
        reference = [optimum(empty_graph, compress_banks(fair, as_masks(option))) for option in options]
        best_static = min(range(len(options)), key=lambda index: (-reference[index], distance[index], options[index]))
        permitted['static'] = options[best_static]
        for policy in ('listed', 'nearest'):
            budget = distance[options.index(case[policy])]
            best = min((index for index, length in enumerate(distance) if length <= budget),
                       key=lambda index: (-score[index], distance[index], options[index]))
            permitted['cap_' + policy] = options[best]
        values = Counter()
        held = []
        for row in case['rows']:
            if row['split'] != 'evaluation':
                continue
            estimates = {key: Fraction(row[key]) for key in metrics if key in row}
            estimates.update({key: remaining_service(row, as_masks(option)) for key, option in permitted.items()})
            for key, estimate in estimates.items():
                assert estimates['individual'] <= estimate <= estimates['synchronized']
                values[key] += estimate
                totals[key] += estimate
            delta = estimates['selected'] - estimates['nearest']
            paired['win' if delta > 0 else 'tie' if delta == 0 else 'loss'] += 1
            held.append(dict(seed=row['seed'], cycles=row['cycles'], values={key: str(value) for key, value in estimates.items()}))
        groups.append(dict(circuit=case['circuit'], mode=case['mode'],
                           distances={key: geometric_distance(option, case['coordinates']) for key, option in
                                      ({key: case[key] for key in ('listed','nearest','selected','transfer')} | permitted).items()},
                           totals={key: str(values[key]) for key in metrics}, evaluation=held))
    output = dict(complete=True, totals={key: str(totals[key]) for key in metrics},
                  selected_vs_nearest_runs=dict(paired), cases=groups,
                  flow_checks=sum(case['flow_checks'] for case in cases), dense_checks=sum(case['dense_checks'] for case in cases))
    (directory / 'recording_audit.json').write_text(json.dumps(output, indent=1) + '\n', encoding='utf-8')
    print(output['totals'], dict(paired), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=['smoke', 'full'])
    summarize(parser.parse_args().scale)
