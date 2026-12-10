import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from checks import validation
from design_runs import capacity_grid, floorplan_grid, stream_grid, timing_grid
from inputs import cultivation_curves, verify_inputs
from placement_runs import placement_grid, placement_stress, portfolio_grid
from pooling import pooling_sweep
from runtime_runs import run_circuits, run_queues
from workloads import generate_workloads


ROOT = Path(__file__).resolve().parents[1]


def dump(path, value):
    def encode(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)

    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        if path.suffix == '.jsonl':
            for record in value:
                stream.write(json.dumps(record, default=encode, allow_nan=False) + '\n')
        else:
            json.dump(value, stream, default=encode, indent=2, allow_nan=False)
            stream.write('\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    parser.add_argument('--workers', type=int, default=min(6, max(1, (os.cpu_count() or 2) // 3)))
    options = parser.parse_args()
    if options.workers < 1:
        parser.error('Worker count must be positive.')
    full = options.scale == 'full'
    if full:
        smoke = ROOT / 'results/smoke/manifest.json'
        if not smoke.exists() or not json.loads(smoke.read_text(encoding='utf-8')).get('complete'):
            parser.error('Run the small smoke suite before the full experiment.')
    output = ROOT / 'results' / options.scale
    output.mkdir(exist_ok=True, parents=True)
    design = json.loads((ROOT / 'data/design.json').read_text(encoding='utf-8'))
    manifest = dict(complete=False, scale=options.scale, workers=options.workers, python=platform.python_version(),
                    inputs=verify_inputs(ROOT), results={})
    dump(output / 'manifest.json', manifest)
    origin = perf_counter()

    def save(name, value):
        target = output / name
        dump(target, value)
        manifest['results'][name] = dict(count=len(value), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        print(name, len(value), round(perf_counter() - origin, 2), flush=True)

    save('validation.json', validation(4 if full else 3))
    records = generate_workloads(ROOT / 'data/circuit_demands.json')
    calibrated = cultivation_curves(ROOT)
    save('cultivation.jsonl', calibrated)
    capacity, profiles = capacity_grid(full, design)
    save('capacity.jsonl', capacity)
    save('expected_ranks.json', profiles)
    save('floorplans.jsonl', floorplan_grid(full, design))
    save('placement.jsonl', placement_grid(full))
    save('portfolios.jsonl', portfolio_grid(full))
    if full:
        save('placement_stress.json', placement_stress())
    save('queues.jsonl', run_queues(full, design, calibrated, options.workers))
    save('circuits.jsonl', run_circuits(full, design, records, options.workers))
    save('reserves.jsonl', pooling_sweep(design[options.scale]['pool_sizes']))
    save('routing_effort.jsonl', timing_grid(full, design))
    save('estimated_capacity.jsonl', stream_grid(full, design))
    manifest.update(complete=True, elapsed_seconds=perf_counter() - origin,
                    source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / 'src').glob('*.py'))},
                    design_sha256=hashlib.sha256((ROOT / 'data/design.json').read_bytes()).hexdigest())
    dump(output / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
