"""Reconstruct the experiment assessment from saved runs and checksum the evidence."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import beta

from trace_ports import outcomes


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    record = json.loads(path.read_bytes())
    assert record['complete']
    return record


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compiler(directory):
    upstream = load(directory/'physical.json')['rows']
    repair = load(directory/'physical_input_repair.json')['rows']
    records = [(item, False) for item in upstream if item['status']=='ok'] + [(item, True) for item in repair]
    keys = {(item['circuit'],item['mode']) for item,_ in records}
    assert len(keys) == len(records)
    for item, normalized in records:
        for policy in ('author', 'rank', 'rank_queue'):
            base = 'normalized_adder' if normalized else item['circuit'].replace('/','_')
            path = directory/'physical_plans'/f'{base}_{item["mode"]}_{policy}.json.gz'
            stats = item['author'] if policy=='author' else item['policies'][policy]
            if not normalized:
                checksum = item['native_plan_sha256'] if policy=='author' else stats['plan_sha256']
                assert sha(path) == checksum
            plan = json.loads(gzip.decompress(path.read_bytes()))['physical_layout']
            assert stats['runtime_steps'] == plan['runtime_steps'] and stats['t_count'] == len(plan['injections'])
            assert stats['allocated_area_patches'] == item['author']['allocated_area_patches']
    policies = {}
    for policy in ['rank','rank_queue']:
        changes = [(row['author']['runtime_steps'], row['policies'][policy]['runtime_steps']) for row,_ in records]
        shares = [1-new/old for old,new in changes]
        policies[policy] = dict(wins=sum(new<old for old,new in changes), ties=shares.count(0),
                                losses=sum(new>old for old,new in changes), mean_reduction=mean(shares),
                                median_reduction=median(shares), original_cycles=sum(old for old,_ in changes),
                                cycles=sum(new for _,new in changes))
    windows = load(directory/'compiled_banks.json')['rows']
    batch = {}
    for denominator in ('2','90'):
        for law in ('independent_within','exclusive_within','common_within'):
            triples = [list(map(Fraction,row['rates'][denominator][law])) for row in windows]
            sums = list(map(sum,zip(*triples)))
            batch[f'q=1/{denominator},{law}'] = dict(sums=list(map(str,sums)), gain=float(sums[1]/sums[0]-1),
                                                improved=sum(bank>marginal for marginal,bank,_ in triples))
    return dict(native_ok=len(records)-len(repair), normalized=len(repair), configurations=len(records),
                circuits=len({item['circuit'] for item,_ in records}), plans=3*len(records),policies=policies,
                windows=len(windows), circuits_with_windows=len({row['circuit'] for row in windows}),batch=batch)


def trace_evidence(directory):
    port_data = load(directory/'trace_ports.json')
    port_lookup = {(row['source'],row['circuit'],row['mode'],row['seed']):row for row in port_data['rows']}
    raw_keys = set()
    scopes = {}
    for study, traces in [('puremagic','puremagic_traces'),('public_arithmetic','arithmetic_traces')]:
        rows = load(directory/(study+'.json'))['rows']
        ready_total, port_total = np.zeros(3,dtype=int), np.zeros(3,dtype=int)
        port_improved=0
        for row in rows:
            basename=f'{row["fixture"]}_{row["mode"]}_{row["seed"]}'
            def extract(extension):
                return gzip.decompress((directory/traces/f'{basename}.{extension}.gz').read_bytes()).decode().splitlines()
            assert len([line for line in extract('check') if line.strip().endswith(' ok')]) == 9
            check_key = (study,row['fixture'],row['mode'],row['seed'])
            raw_keys.add(check_key)
            port = port_lookup[check_key]
            indices = [row['all_ids'].index(node) for node in port['monitored_ids']]
            masks = [int(''.join(line[index] for index in indices),2) for line in extract('ready')]
            assert len(masks) == row['cycles']
            counts = np.bincount(masks,minlength=16)
            result = outcomes([0]+[1]*15,counts)
            assert result == [Fraction(row[key])*row['cycles'] for key in ('marginal','banks','synchronized')]
            assert (np.sum([datum['counts'] for datum in port['strata']],axis=0) == counts).all()
            for datum in port['strata']:
                assert outcomes(datum['ranks'],np.array(datum['counts'])) == datum['limits']
            assert np.sum([datum['limits'] for datum in port['strata']],axis=0).tolist() == port['limits']
            ready_total += result
            port_total += port['limits']
            port_improved += int(port['limits'][1]>port['limits'][0])
        scopes[study]=dict(schedules=len(rows),cycles=sum(row['cycles'] for row in rows),readiness=ready_total.tolist(),
                           independent_checker_passes=len(rows),native_trace_comparisons=sum(row['byte_equal_native_trace'] for row in rows),
                           port_counts=port_total.tolist(),port_improved=port_improved)
    assert raw_keys == set(port_lookup)
    return dict(groups=scopes,networkx_checks=port_data['networkx_checks'],
                all_port_counts=np.sum([row['port_counts'] for row in scopes.values()],axis=0).tolist())


def stages(directory):
    report=load(directory/'protocol_yields.json')
    alpha=.05/(2*len(report['rows']))
    def interval(hits,total):
        return (float(beta.ppf(alpha/2,hits,total-hits+1)) if hits else 0.,
                float(beta.ppf(1-alpha/2,hits+1,total-hits)) if hits<total else 1.)
    overlaps=0
    errors=[]
    for row in report['rows']:
        raw=np.frombuffer(gzip.decompress((directory/row['bitstream']).read_bytes()),dtype=np.uint8)
        assert int(np.unpackbits(raw)[:row['shots']].sum())==row['accepted']
        fresh=interval(row['accepted'],row['shots'])
        reference=interval(row['author_accepted'],row['author_shots'])
        overlaps+=int(max(fresh[0],reference[0])<=min(fresh[1],reference[1]))
        errors.append(abs(row['accepted']/row['shots']-row['author_accepted']/row['author_shots']))
    for group in report['independently_sampled_four_output_batches']:
        assert outcomes(group['ranks'],np.array(group['joint_histogram'])) == group['limits']
    return dict(settings=len(report['rows']),shots=sum(row['shots'] for row in report['rows']),
                maximum_absolute_yield_difference=max(errors),simultaneous_interval_overlaps=overlaps,
                grouping_cases=[row['limits'] for row in report['independently_sampled_four_output_batches']])


def certify(directory):
    telemetry=load(directory/'telemetry.json')
    rows=telemetry['rows']
    rates=[[Fraction(row['rates'][key]) for key in ('marginals','banks','product')] for row in rows]
    for row in rows:
        witness=row['limiting']
        cost, coupling=np.array(witness['cost']), np.array(witness['coupling'])
        left, right=np.array(witness['left_prices']),np.array(witness['right_prices'])
        assert np.all(coupling>=0) and np.all(left[:,None]+right[None,:]<=cost)
        assert coupling.sum(axis=1).tolist()==row['left_counts'] and coupling.sum(axis=0).tolist()==row['right_counts']
        assert int((cost*coupling).sum())==left@row['left_counts']+right@row['right_counts']==witness['unit_cost']
        assert Fraction(witness['unit_cost'],witness['denominator'])==Fraction(row['rates']['banks'])
    local=load(directory/'bank_benchmarks.json')
    validation=load(directory/'bank_validation.json')
    selections=load(directory/'decision_samples.json')['rows']
    modes=load(directory/'asymmetric_pairs.json')
    special=load(directory/'pair_capacity.json')
    comparison=load(directory/'coupling_comparison.json')
    return dict(configurations=len(rows),exact_coalitions=sum(row['certified_groups'] for row in rows),
                integer_assignment_checks=telemetry['independent_transport_checks'], highs_checks=sum(row['highs_checked'] for row in local['rows']),
                improved=sum(bank>marginal for marginal,bank,_ in rates),improved_over_local=sum(Fraction(row['exact'])>Fraction(row['local_lower']) for row in local['rows']),
                median_ratio=float(median(bank/marginal for marginal,bank,_ in rates)),maximum_ratio=float(max(bank/marginal for marginal,bank,_ in rates)),
                optimistic_products=sum(product>bank for _,bank,product in rates),
                partition_five_hits=sum(Fraction(row['rate'])>=Fraction(1,5) for row in local['partitions'] if len(row['sites'])==5),
                partition_count=len(local['partitions'])//2,sharpness=[row['factor'] for row in validation['sharpness']],
                equal_corner_checks=sum(row['checked_groups'] for row in special['checked']),
                asymmetric_checks=sum(row['laws']*row['groups'] for row in modes['audits']),
                enumeration_ablation={key:sum(row[key] for row in comparison['rows'])
                                      for key in ('full_vertices','corner_vertices','reduced_vertices','checked_groups')},
                checked_cuts=comparison['verified_cuts'],
                finite_sample_coverage=[sum(row['covers'] for row in validation['finite_sample']),len(validation['finite_sample'])],
                frontier=[row['frontier'] for row in validation['enabled_factory_frontier']],
                selection=[dict(n=count, trials=len(subset), optimal=sum(row['chosen_best'] for row in subset),
                                target=sum(row['certified_target'] for row in subset),coverage=sum(row['covers'] for row in subset),
                                median_lower=median(row['lower95'] for row in subset), radial_target=sum(row['radial_target'] for row in subset),
                                radial_coverage=sum(row['radial_covers'] for row in subset),radial_median=median(row['radial_lower95'] for row in subset))
                           for count in sorted({row['samples_per_bank_per_split'] for row in selections})
                           if (subset:=[row for row in selections if row['samples_per_bank_per_split']==count])])


def summarize_queues(directory):
    simulation=load(directory/'decision_queues.json')
    result={}
    for law,capacities in simulation['exact_rates'].items():
        runs=[row for row in simulation['rows'] if row['law']==law]
        ending={}
        for label in simulation['sites']:
            trajectories=[row['configurations'][label] for row in runs]
            for trial in trajectories:
                for backlogs,excess in zip(trial['backlogs'],trial['excess_arrivals_into_cut']):
                    assert min(backlogs)>=0 and sum(backlogs[index] for index in simulation['cut_ports'])>=max(0,excess)
            ending[label]=[sum(trial['backlogs'][-1]) for trial in trajectories]
        result[law]=dict(rates=capacities,runs=len(runs),epochs=simulation['checkpoints'][-1],
                         median_final_backlog={label:median(values) for label,values in ending.items()},
                         smaller_backlog_pairs=sum(first<second for first,second in zip(ending['certified'],ending['product_tie'])))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    scale=parser.parse_args().scale
    directory=ROOT/'results/assessment'/scale
    if scale=='full':
        assert load(directory.parent/'smoke/assessment_summary.json')['complete']
    layers=load(directory/'dascot.json')['rows']
    placements=load(directory/'layout_holdout.json')['rows']
    summary=dict(complete=True,model=certify(directory),queues=summarize_queues(directory),compiler=compiler(directory),traces=trace_evidence(directory),
                 protocol=stages(directory),routed_layers=len(layers),layer_equal=sum(row['author']==row['exact'] for row in layers),
                 held_out=dict(layouts=len(placements),enumerated=sum(row['reference_portfolio_count'] for row in placements),
                               evaluations=sum(row['search_evaluations'] for row in placements),greedy_optimal=sum(row['greedy']==row['exact'] for row in placements)))
    output=directory/'assessment_summary.json'
    output.write_text(json.dumps(summary,indent=1)+'\n',encoding='utf-8')
    manifest=directory/'assessment_manifest.json'
    paths=[path for path in directory.rglob('*') if path.is_file() and path!=manifest]
    paths.extend(path for path in (ROOT/'src').iterdir() if path.suffix in {'.py','.patch'})
    paths.extend(path for path in (ROOT/'data').rglob('*') if path.is_file())
    paths.extend(path for path in directory.parent.glob('*.md'))
    paths.extend(path for path in (directory.parent/'figures').glob('*') if path.suffix.lower() in {'.pdf','.svg','.png'})
    paths.extend([ROOT/'requirements.txt',ROOT/'README.md'])
    if (ROOT/'requirements-assessment.txt').exists():
        paths.append(ROOT/'requirements-assessment.txt')
    manifest.write_text(json.dumps({path.relative_to(ROOT).as_posix():sha(path) for path in sorted(set(paths))},indent=1)+'\n',encoding='utf-8')
    print(scale, 'verified',summary['compiler']['plans'],'plans,',len(paths),'indexed files.')


if __name__=='__main__':
    main()
