# Shared magic-state routing

The MIT license covers the original software in this repository. Third-party circuits, code, and protocol data retain their upstream licenses and notices.

**Certifying magic-state delivery in lattice surgery from partially synchronized factory records**

Description: code, simulated factory records and saved results that regenerate every table and figure of the article, with commands for the smoke and full runs.

The article uses simulated batches, public quantum circuits and the published implementations listed below. An epoch in the capacity calculation, a completed compiler time step and an attempt in the cultivation simulator are different units. Sections S5 and S6 of the supplementary material define the measurements.

## Reconstruct the numerical comparisons

Use Python 3.11 and the packages in `requirements-assessment.txt`. The commands below run from the root of the extracted archive. The first two commands reconstruct capacity, circuit, queue and protocol totals from the saved records and check the exact transport certificates. The figure program reads the saved totals without rerunning an experiment.

```powershell
python -m pip install -r requirements-assessment.txt
python -X utf8 src/assessment_summary.py smoke
python -X utf8 src/assessment_summary.py full
python -X utf8 src/frontier_study.py smoke
python -X utf8 src/frontier_study.py full
python -X utf8 src/manuscript_figures.py
python -X utf8 src/workflow_diagram.py
```

| Measurement | Saved records in `results/assessment/full/` |
| --- | --- |
| Capacity by layout, group and supply distribution | `telemetry.json`, `bank_validation.json`, `bank_benchmarks.json` |
| Two-output transport reduction and candidate counts | `asymmetric_pairs.json`, `pair_capacity.json`, `coupling_comparison.json` |
| Factory choices and validation means from independent splits | `decision_samples.json` |
| Paired arrivals, selected sites, coupling and queue counts | `decision_queues.json` |
| Physical plans, original program checks and timing | `physical.json`, `physical_input_repair.json`, `physical_plans/` |
| MiniFlash injection windows and single-batch rank tables | `compiled_banks.json` |
| DasCot layer selections and disjoint paths | `dascot.json` |
| PureMagic occupancy, readiness and conditional service | `puremagic_traces/`, `arithmetic_traces/`, `trace_ports.json` |
| Cultivation stage parameters, acceptances and reference counts | `protocol_yields.json`, `protocol_acceptance/` |
| Rate matching, block-moment and enumeration comparisons, scaling | `frontier.json` |
| Fixed stationary laws with persistent readiness, 24 paired seeds per condition | `markov_stress.json` |
| Multi-bank rank, distance budgets and 48 initial evaluation schedules | `flat_validation.json`, `recording_choice.json`, `recording_audit.json` |
| Frozen recording choices and 192 new schedules | `frozen_runs.json`, `frozen_traces/`, `frozen_replay.json` |
| Rotating pair counters and a second independent 192 schedules | `partial_calibration.json`, `rotating_runs.json`, `rotating_traces/`, `rotating_replay.json` |

The article numbers factory sites starting at one. Arrays and lists of site indices in the numerical records start at zero. To check the five-factory case, select the layouts `(0,1,2,4,5)` and `(0,1,3,4,5)` in `decision_queues.json`. The right-port cut admits an independent check directly on the grid as described in section S5.

### Check the new cohorts using the supplied traces

These commands start from the supplied original 96 schedules and the two sets of raw, newly generated schedules. They compute ranks, rational primal/dual objectives, recording choices, finite counts, paired intervals and the weak result at the minimum-distance budget. No compiler checkout is needed for this replay. First generate both splits of `recording_choice`, since the smaller frozen-replay test deliberately exercises policies learned on the full calibration split. Time measurements in the output can vary between machines.

```powershell
foreach ($scale in @('smoke','full')) {
    foreach ($study in @('markov_stress','flat_validation','recording_choice','recording_audit')) {
        python -X utf8 "src/$study.py" $scale
        if ($LASTEXITCODE) { throw $study }
    }
}
foreach ($scale in @('smoke','full')) {
    python -X utf8 src/frozen_replay.py $scale
    if ($LASTEXITCODE) { throw 'fixed recording replay' }
    python -X utf8 src/partial_calibration.py $scale
    if ($LASTEXITCODE) { throw 'rotating calibration' }
    python -X utf8 src/frozen_replay.py $scale --rotating
    if ($LASTEXITCODE) { throw 'rotating recording replay' }
}
python -X utf8 src/manuscript_figures.py
```

The fast checks `python -X utf8 src/verify_delivery.py smoke` and `python -X utf8 src/verify_delivery.py full` re-aggregate run totals, verify the native checker logs, recompute the bootstrap intervals and verify that the two cohorts have disjoint seeds. To generate the cohorts from the pinned native scheduler itself, add `--checkout $Pure --instrumented $Observed --native $Native` to each `frozen_replay.py` command. Each cohort has its own seed range, policy checksum and run manifest. All comparisons share arrivals or scheduler trajectories within a run; confidence intervals for delivery ratios resample entire runs within circuit and routing mode. The package includes the raw readiness and topology for independent recalculation. The rotating selector uses pair histograms alone, conditional on routing geometry; it reads only the four scheduled pairs on each calibration cycle.

## Batch deadlines and time to a measured output

All durations are simulated logical steps or injection epochs as identified in each record. The gradient uses synchronized fresh batches and one in-flight shot per port. The compiled workloads retain outputs and restart immediately on failure or consumption. `data/gradient_design.json` and `data/latency_design.json` give their clocks, seeds, demand and calibration settings. `data/gradient_inputs/`, `data/search_inputs/` and `data/spin_inputs/` hold the OpenQASM circuits. The deployment records preserve whole run pairs for the intervals.

From the supplied records, run the smoke calculation first and then the full calculation. The first group reconstructs the batch and gradient applications, including the matched-precision port swap, the ensemble of 256 sampled supply laws and the erasure sensitivity. The second group recomputes compiled results and validates the two clock implementations. Each command uses the locally installed Python environment.

```powershell
foreach ($scale in @('smoke','full')) {
    foreach ($study in @('completion_fluctuations','layout_dominance','batch_completion','gradient_task','gradient_sensitivity','gradient_ensemble','gradient_retries','renewal_validation','dispatch_validation')) {
        python -X utf8 "src/$study.py" $scale
        if ($LASTEXITCODE) { throw $study }
    }
    python -X utf8 src/latency_analysis.py $scale
    python -X utf8 src/latency_analysis.py $scale --search
    python -X utf8 src/latency_analysis.py $scale --spin
    python -X utf8 src/application_summary.py $scale
    if ($LASTEXITCODE) { throw 'application summary' }
}
python -X utf8 src/latency_figure.py
```

To regenerate fresh supply records with the published seeds and invoke the physical checker, set `$Mini` to the pinned MiniFlash checkout described below. Its documented Python and external dependencies must be installed. `--compile-inputs` rebuilds route catalogues and checks their instructions; omit that flag to reuse the supplied physical programs. A physical-check count is recorded when a checkout is supplied. `renewal_v2_suite`, `renewal_v2_search` and `renewal_v2_spin` contain the fixed-dispatch runs. The corresponding `dispatch_*` directories contain the eight-policy comparisons. `application_summary.json` gives model and replay totals separately, including campaign-level intervals and one-time charges. `gradient_task.json` and `gradient_sensitivity.json` use different random streams. `gradient_ensemble.json` resamples entire laws. `gradient_retries.json` uses the nominal requested quotas during all retries.

```powershell
foreach ($scale in @('smoke','full')) {
    python -X utf8 src/grover_inputs.py $scale
    python -X utf8 src/spin_inputs.py $scale
    foreach ($group in @('suite','search','spin')) {
        $options = @()
        if ($group -ne 'suite') { $options = @("--$group") }
        python -X utf8 src/runtime_closed_loop.py $scale --checkout $Mini --compile-inputs @options
        if ($LASTEXITCODE) { throw 'buffered replay' }
        python -X utf8 src/latency_analysis.py $scale @options
        python -X utf8 src/dispatch_study.py $scale $group --checkout $Mini
        if ($LASTEXITCODE) { throw 'adaptive dispatch' }
    }
    python -X utf8 src/application_summary.py $scale
}
```

## Upstream implementations

The physical compiler is [MiniFlash, revision 8b04907](https://github.com/Nozidoali/MiniFlash/tree/8b049079af54453c53bc96b43358a3945a4866e2). The layer-selection comparison uses the original annealing routine from [WISQ, revision 97c12a5](https://github.com/qqq-wisc/wisq/tree/97c12a5e22cf16e37288c60a0a5735c58c6fe8ca). The two-port traces use [PureMagic, revision 8cd7ecc](https://github.com/BQSKit/PureMagic/tree/8cd7ecca0850f0714932963af1ed4ef760a0fea6) and the `cyclosynth` submodule at `7e7acd624ec8844d8b42685527f448b198e3ab95`. Its cultivation-time model follows the survival curve used by that revision. `src/puremagic_observe.patch` records readiness immediately before routing. The protocol comparison uses the authors' published [surface-code cultivation simulator, revision ec28f6b](https://github.com/tomirendo/surface-code-magic-state-cultivation/tree/ec28f6b95d7e7dad30f01e2ac8f37e9ed6c69dbc). The arithmetic inputs and their licence are in `data/qasmbench/`.

For a calculation from scratch, build the upstream programs at the specified revisions. MiniFlash's `scripts/download_lassynth.py` retrieves its synthesis tables. Install the ZX interface to Stim from its pinned source. In PureMagic build its `puremagic` and `transpile` executables with `cargo build --locked --bin puremagic --bin transpile`. Preserve the native executable, apply the observation patch with `git apply`, and rebuild the instrumented executable. The PureMagic runners accept paths to these three executables in a local Linux environment. Results from generated circuits include all data used by the analysis.

```powershell
python -m pip install "stimzx @ git+https://github.com/quantumlib/Stim.git@0fdddef863cfe777f3f2086a092ba99785725c07#subdirectory=glue/zx"
```

Assign the four repository locations to `$Mini`, `$Wisq`, `$Pure` and `$High`. Assign the PureMagic transpiler, observed executable and native executable to `$Trans`, `$Observed` and `$Native`. Run a small instance of each calculation before the full run.

```powershell
foreach ($scale in @('smoke','full')) {
    foreach ($study in @('telemetry_study','bank_validation','decision_samples','decision_queues','bank_benchmarks','pair_study','asymmetric_study','coupling_comparison','layout_holdout')) {
        python -X utf8 "src/$study.py" $scale
        if ($LASTEXITCODE) { throw $study }
    }
    python -X utf8 src/physical_study.py $scale $Mini
    python -X utf8 src/physical_input_repair.py $scale $Mini
    python -X utf8 src/compiled_banks.py $scale $Mini
    python -X utf8 src/dascot_study.py $scale $Wisq
    python -X utf8 src/puremagic_study.py $scale $Pure $Observed $Native
    python -X utf8 src/public_arithmetic.py $scale $Pure $Trans $Observed $Native
    python -X utf8 src/trace_ports.py $scale
    python -X utf8 src/protocol_yields.py $scale $High
    python -X utf8 src/assessment_summary.py $scale
}
```

The factory-site study on the compiled floorplan reads layout files copied from the [Lattice Surgery Compiler, revision 82a1cbe](https://github.com/latticesurgery-com/liblsqecc/tree/82a1cbe64717a64a289dd4b0d02e3dc38cae3890). Their hashes and licence are in `data/compiler_layouts/`, so no compiler checkout is needed. The plot reads only the stored results.

```powershell
foreach ($scale in @('smoke','full')) {
    python -X utf8 src/compiler_decisions.py $scale
    python -X utf8 src/compiler_queues.py $scale
}
python -X utf8 src/compiler_figure.py
```

For the six-port diagram, `src/six_port_diagram.py` uses diagrams.net and Inkscape. Its `.drawio`, `.svg`, selectable PDF and editable PDF/LaTeX overlay accompany the manuscript sources. The plots retain editable SVG files and plotting code. The typesetting sources include the IOP Publishing class. Compile `main.tex` and `supplementary.tex` independently twice with pdfLaTeX from the manuscript source directory.

## Completion through readout, geometry records and protected storage

The following calculations use the archived full compiler and scheduler records. Run both scales for each calculation before starting the next. The first two controls in the storage comparison use independent depolarizing errors on data qubits with ideal syndrome extraction. The separate detector simulation adds noise to the syndrome circuit and samples the ages from fresh complete jobs. The latter uses Stim 1.15.0 and PyMatching 2.4.0. The six bounds in its output share a familywise error allowance of 0.05. The experimental unit is one circuit execution.

```powershell
foreach ($study in @('geometry_records','validation_scores','interleaved_shots','persistent_jobs','buffer_models','domain_transfer','storage_channel','storage_execution','noisy_storage_jobs')) {
    foreach ($scale in @('smoke','full')) {
        python -X utf8 "src/$study.py" $scale
        if ($LASTEXITCODE) { throw $study }
    }
}
python -X utf8 src/verify_workload.py
python -X utf8 src/latency_figure.py
```

`buffer_models.json` contains the five-law, 31-circuit comparison, aggregate times by calibration campaign and the ceiling over allowed actions. `interleaved_shots.json` contains the paired final readouts, last injection epochs and occupied data-patch lifetimes. `storage_channel.json` gives the enumerated Pauli weight spectra. `storage_execution.json` contains paired expiry-policy trajectories. `noisy_storage_jobs.json` includes per-age fault counts and whole-circuit counts, including age-zero outputs separately. All are under `results/assessment/full/`.

`persistent_jobs.json` contains four persistence levels, paired complete-job durations, the parameters of the uniform Markov completion bound, and rational positive-vector certificates for the competing layout. `domain_transfer.json` compares the controllers on a fresh set of equal- and unequal-yield site profiles, including a site-specific fit of shared dependence.
