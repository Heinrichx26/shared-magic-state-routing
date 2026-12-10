"""Verify the published recording-policy totals from per-run records."""

import argparse
import gzip
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from frozen_replay import digest, intervals


def verify(directory):
    seeds, summary = set(), {}
    for name in ('frozen', 'rotating'):
        replay = json.loads((directory / (name + '_replay.json')).read_bytes())
        native = json.loads((directory / (name + '_runs.json')).read_bytes())
        assert replay['complete'] and digest(replay['frozen']) == native['policies_sha256'] == replay['policies_sha256']
        assert len(native['rows']) == len(replay['rows']) == replay['schedules']
        totals, settings = Counter(), Counter()
        for row, source in zip(replay['rows'], native['rows']):
            circuit, mode, seed = row['circuit'], row['mode'], row['seed']
            assert (source['fixture'], source['mode'], source['seed'], source['cycles']) == (circuit, mode, seed, row['cycles'])
            assert seed not in seeds
            seeds.add(seed)
            settings[circuit, mode] += 1
            stem = directory / (name + '_traces') / f'{circuit}_{mode}_{seed}'
            check = gzip.decompress(stem.with_suffix('.check.gz').read_bytes())
            assert len(re.findall(rb'^\s*(?:exclusivity|terminals|connectivity|duration|dependencies|magic|completeness|qubits|frame)\s+ok\s*$', check, re.M)) == 9
            count = {key: Fraction(value) for key, value in row['service'].items()}
            assert min(count.values()) == count['individual'] and max(count.values()) == count['synchronized']
            totals.update(count)
        assert {key: str(value) for key, value in totals.items()} == replay['totals']
        assert sum(row['cycles'] for row in replay['rows']) == replay['cycles']
        assert intervals(replay['rows']) == replay['bootstrap_ratio_95']
        if directory.name == 'full':
            assert len(settings) == 16 and set(settings.values()) == {12}
            assert sum(row['byte_equal_native_trace'] for row in native['rows']) == 16
        summary[name] = dict(schedules=len(native['rows']), cycles=replay['cycles'], totals=replay['totals'])
    if directory.name == 'full':
        first, second = summary['frozen'], summary['rotating']
        assert [first['totals'][key] for key in ('selected','nearest','synchronized','cap_listed','listed','cap_nearest')] == ['64307','63057','68696','63731','62628','63083']
        assert [second['totals'][key] for key in ('rotating','nearest','selected','synchronized')] == ['62436','61489','62765','67549']
        assert [first['cycles'], second['cycles']] == [52576,52666]
        calibration = json.loads((directory/'partial_calibration.json').read_bytes())
        assert (calibration['cycles'],calibration['used']) == (13260,12656)
        holdout = json.loads((directory/'recording_audit.json').read_bytes())
        assert (holdout['flow_checks'],holdout['dense_checks']) == (4096,1059)
        assert [holdout['totals'][key] for key in ('nearest','static','selected','synchronized')]==['15406','15409','15819','16948']
        dense = json.loads((directory/'flat_validation.json').read_bytes())['cases']
        assert Counter(entry['rank'] for entry in dense) == {2:4, 3:388, 4:308}
        queues = json.loads((directory/'markov_stress.json').read_bytes())
        assert len(queues['rows'])==288 and queues['exact_capacity_factors']['bottleneck']=={'certified':'5/24','product_tie':'7/36'}
        contrast = next(entry for entry in queues['groups'] if entry.get('contrast') and entry['law']=='bottleneck' and entry['persistence']==.99)
        assert contrast['paired_bootstrap_95_interval']==[1716,4198] and contrast['paired_endpoint_backlog_difference_median']==2645
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=['smoke','full'])
    folder = Path(__file__).resolve().parents[1]/'results/assessment'/parser.parse_args().scale
    print(json.dumps(verify(folder), indent=1))
