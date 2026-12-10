"""Paired replay of checked MiniFlash programs with identical physical resources."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from phase_schedule import replay


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'data/physical_benchmark.json'


def summarize(program):
    stats = program.stats()
    keys = ('runtime_steps', 'patch_cell_slices', 'allocated_area_patches', 't_count', 'wait_levels',
            'used_factory_count', 'peak_concurrent_injections')
    return {key: stats[key] for key in keys}


def save_program(target, program):
    payload = json.dumps(program.to_dict(), separators=(',', ':'), sort_keys=True).encode()
    target.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
    return hashlib.sha256(target.read_bytes()).hexdigest()


def run(scale, checkout):
    config = json.loads(DESIGN.read_bytes())
    commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != config['commit']:
        raise ValueError(f'Expected {config["commit"]}, got {commit}')
    sys.path[:0] = [str(checkout), str(checkout / '.external')]
    import main as upstream
    from miniflash import physical

    out = ROOT / 'results/assessment' / scale
    out.mkdir(parents=True, exist_ok=True)
    plans = out / 'physical_plans'
    plans.mkdir(exist_ok=True)
    if scale == 'full':
        smoke = json.loads((out.parent / 'smoke/physical.json').read_bytes())
        assert smoke['complete'] and all(row['status'] == 'ok' for row in smoke['rows'])
    rows = []
    summary = dict(commit=commit, scope='upstream default template synthesis, oriented physical back end',
                   config_sha256=hashlib.sha256(DESIGN.read_bytes()).hexdigest(), rows=rows, complete=False)
    target = out / 'physical.json'
    for family, circuits in config['cases'].items():
        for name in circuits:
            if scale == 'smoke' and name not in config['smoke']:
                continue
            source = checkout / 'benchmarks' / (name + '.qasm')
            for factories, mode in (config['resources'][:1] if scale == 'smoke' else config['resources']):
                row = dict(family=family, circuit=name, factories=factories, mode=mode, smoke_input=name in config['smoke'],
                           qasm_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
                try:
                    start = perf_counter()
                    original = upstream.compile(source, cache_dir=out / 'template_cache', factories=factories,
                                                factory_mode=mode, factory=config['factory'], use_sat=False)
                    row['native_compile_seconds'] = perf_counter() - start
                except Exception as error:
                    row.update(status='upstream_failure', error=f'{type(error).__name__}: {error}')
                else:
                    filename = name.replace('/', '_') + '_' + mode
                    row.update(status='ok', author=summarize(original), policies={})
                    row['native_plan_sha256'] = save_program(plans / (filename + '_author.json.gz'), original)
                    for policy in ['author', *config['policies']]:
                        start = perf_counter()
                        changed = replay(original, policy)
                        seconds = perf_counter() - start
                        actual = summarize(changed)
                        assert not physical.check(changed)
                        for key in ('allocated_area_patches', 't_count'):
                            assert row['author'][key] == actual[key]
                        if policy == 'author':
                            assert actual == row['author']
                            row['native_replay_seconds'] = seconds
                        else:
                            actual['plan_sha256'] = save_program(plans / (filename + '_' + policy + '.json.gz'), changed)
                            actual['schedule_seconds'] = seconds
                            row['policies'][policy] = actual
                rows.append(row)
                print(scale, name, mode, row['status'], row.get('author', {}).get('runtime_steps'), flush=True)
                target.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    summary['complete'] = True
    target.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    parser.add_argument('checkout', type=Path)
    args = parser.parse_args()
    run(args.scale, args.checkout.resolve())
