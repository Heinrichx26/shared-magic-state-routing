# Sharing Entanglement Between Distributed Phase Gates and Magic-State Delivery

Yanhong Lu, Independent Researcher, Chengdu, China

This archive contains the code and results for quantum processors sharing entanglement between phase gates and magic-state injections. [Project repository](https://github.com/Heinrichx26/shared-magic-state-routing).

For the matched forward-correction comparison, `phase_audit.py` compares timing columns 7 and 8 of plan 5 on each test calendar. Both allow independent starts and parallel cleanup. `results/phase_audit_full.json` also reports conditional intervals, slot overhead sensitivities and the fixed-angle matching certificates.

`phase_interval_study.py` produces Table II and Fig. 5 from complete circuits. Each of 504 configurations contains the same placement, batch order and synthesized gate costs for `reference` and `interval`. The first holds both endpoints until the sender measures and erases all controls after the batch. The second releases the receiver after the grant and retains eligible controls. For each record, take one minus the ratio of mean times over trials 4–15, then average across records. The ratio of summed times is in `totals`. The ordered `comparisons` field maps each contrast to the numerator and denominator positions in `arms`. `audit` stores counts by delay in slots for distinct requests through the longest interval run on each shared record. Layout, size, trial, edge and release order identify a request. The group `QASMBench` covers the unmodified source files, and `SATLIB` covers separately constructed circuits.

`mesh_study.py` compares the schedules on the same Fourier circuit, topology, layout and link records. `mesh_inputs.py` follows each parity through the source circuit, merges identical phases between Hadamards and verifies gate costs. The rotation library uses `t` and `d` for the single-gate implementations of positive and negative pi/4. `mesh_windows.py` implements the interval recurrence and exhaustive checks. `mesh_service.py` builds the distribution paths and replays physical link usage. In `records`, runs are indexed by link record, then method; the three values are slots, transfers using an alternative predecessor, and the peak total pair count on any link. Fig. 6 averages the 160-wire records for methods 0, 4 and 6. `mesh_repair.py` checks the minimum relay count after each single-edge outage before distribution. The optional `--download` flag of `mesh_inputs.py` retrieves missing source circuits from the pinned QASMBench revision; ordinary runs are offline.

`phase_pipeline.py` replays physical pair inventories for the six policies listed in `variants`. `phase_overlap.py` tracks which registers can be used between transmissions. The `block` clock reproduces the earlier tracked schedule under discarding. `logical` and `synthesis` include all interleaved local operations and final measurements; `weighted` changes hosts within the same message plan using the synthesis lengths. The public circuits have local elementary gates and independent background injection streams. A load of 0.35 or 0.70 multiplies the edge generation probability. The full study uses layouts 2–7 and a separate 8–13 series for the synthesis comparison. The 12 test calendars for each layout use trials 4–15. Matched resampling retains the workload and topology groups on each calendar. The first three rows of the supplementary `phase-end` figure use `overlap_vs_reserved`; the fourth uses `vs_original_reserved` on the initial layouts. `holdout_all` compares the same policies on the additional layouts.

| Resource | Contents |
| --- | --- |
| [Source code](src/) | Placement, admission control, circuit simulation and checks |
| [Data](data/) | Public QASMBench circuits and compiled inputs |
| [Results](results/) | Paired simulation records, numerical bounds and timing comparisons |
| [Fig. 2](results/paired_bank_full.json) | Matched pair storage, reservations and reference departures |
| [Table I](results/service_summary_full.json) | Savings and paired intervals over conservative prediction, second contrast in each cell |
| [Fig. 3](results/horizon_study_full.json) | Pair lifetimes, absolute completion times and matched release shifts |
| [Fig. 4](results/fixed_arrivals_full.json) | Identical external releases and concentrated demand |
| [Block comparisons](results/phase_service_full.json) | Per-edge traffic, paired block times and injection calendars |
| [Table II and Fig. 5](results/phase_interval_study_full.json) | Fixed placements with 8 or 16 working qubits, interval selection, matched controls and injection audit |
| [Fig. 6](results/mesh_study_full.json) | Fourier circuits on grids and hypercubes with 8–64 processors |
| [Fourier inputs](results/mesh_inputs_full.json) | Phase counts, file digests and synthesis errors |
| [Single-link outages](results/mesh_repair_full.json) | Additional pair budget at fixed receiving sites |
| [Paired load sensitivity](results/mesh_robust_full.json) | Doubled injection rates, best of five alternatives per configuration, resampling layouts within width and processor count |
| [Complete circuits](results/phase_pipeline_full.json) | Physical inventory replay, complete public circuits and synthesis costs |
| [Schedule choices](results/phase_limits_full.json) | Development layouts 14–16, formulas 01–03, all 14 feasible schedules |
| [Per-link limits](results/phase_bound_full.json) | Layouts 17–19, formulas 04–06, with and without matched protocol choices |
| [Verification](results/phase_checks_full.json) | Exhaustive cut and quantum measurement checks |
| [Memory limits](results/phase_memory_full.json) | Capacity-constrained batching and sensitivity to the operation clock |
| [Tree placements](results/phase_study_full.json) | Communication plans, working registers and rotation loads |
| [Public input records](results/network_inputs_full.json) | Source digests, decomposition checks and rotation synthesis errors |
| [Two-operation optimum](results/service_frontier_full.json) | Rational policy evaluation and 5,187 risk-budget comparisons |
| [Figures](article/figures/) | Vector plots and editable sources |

The link and factory traces are simulated. The [QASMBench license](data/qasmbench/LICENSE) applies to the public circuit files. The [input manifest](data/qasmbench/provenance.json), [network inputs](results/network_inputs_full.json) and [large-circuit records](results/public_inputs_full.json) identify the source revision and file digests.

The [SATLIB](https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html) uniform satisfiable 3-SAT sets UF20-91 and UF50-218 supply formulas 01–09 per size. [Derived phase masks](data/network/satlib_costs.json) include source URLs, archive members and member digests. To regenerate only these masks online, run `python -B src/phase_inputs.py`; it verifies both archive digests and the truth table of each clause. Ordinary experiments use the saved masks offline. Layouts 20–22 use formulas 07–09, the same eight QASMBench circuits and new link draws. `phase_intervals.py` checks interval selection by enumeration and evaluates feedback maps. `phase_reuse.py` schedules retained paths. `phase_budget.py` and `phase_packing.py` construct the ordered and reordered batches. Each processor needs one additional working qubit per retained message during intervening batches.

## Check the saved results

From the repository root, run `python -B src/recount.py smoke` followed by `python -B src/recount.py full` to verify assignment selection. For request statistics run `python -B src/service_summary.py smoke` and then `python -B src/service_summary.py full`. To regenerate the figures and tables from the saved results, install the dependencies below and run `python -B src/figures.py`, `python -B src/request_figures.py` and `python -B src/placement_table.py`.

## Reproduce the experiments

Use Python 3.11 and the packages listed in `requirements.txt`. Run from the extracted directory, with assertions enabled. Use a separate working copy to preserve the archived results. `SHA256SUMS` covers all supplied files except itself. The test runs exercise smaller parameter sets. Run each test before its full calculation.

```text
python -m pip install -r requirements.txt
python -B src/certify.py smoke
python -B src/certify.py full
python -B src/scaling.py smoke
python -B src/scaling.py full
python -B src/erasure.py smoke
python -B src/erasure.py full
python -B src/imbalance.py smoke
python -B src/imbalance.py full
python -B src/replay.py smoke
python -B src/replay.py full
python -B src/analyse.py smoke
python -B src/analyse.py full
python -B src/sparse.py smoke
python -B src/sparse.py full
python -B src/distributed.py smoke
python -B src/distributed.py full
python -B src/persistence.py smoke
python -B src/persistence.py full
python -B src/deadlines.py smoke
python -B src/deadlines.py full
python -B src/allocation.py smoke
python -B src/allocation.py full
python -B src/dependency.py smoke
python -B src/dependency.py full
python -B src/blocks.py smoke
python -B src/blocks.py full
python -B src/design.py smoke
python -B src/design.py full
python -B src/heldout.py smoke
python -B src/heldout.py full
python -B src/calibration.py smoke
python -B src/calibration.py full
python -B src/public_inputs.py smoke
python -B src/public_inputs.py full
python -B src/admission.py smoke
python -B src/admission.py full
python -B src/mixed_service.py smoke
python -B src/mixed_service.py full
python -B src/frontier.py smoke
python -B src/frontier.py full
python -B src/validation.py smoke
python -B src/validation.py full
python -B src/alternating.py smoke
python -B src/alternating.py full
python -B src/recount.py smoke
python -B src/recount.py full
python -B src/request_study.py smoke
python -B src/request_study.py full
python -B src/fixed_arrivals.py smoke
python -B src/fixed_arrivals.py full
python -B src/schedule_study.py smoke
python -B src/schedule_study.py full
python -B src/paired_bank.py smoke
python -B src/paired_bank.py full
python -B src/service_summary.py smoke
python -B src/service_summary.py full
python -B src/service_frontier.py smoke
python -B src/service_frontier.py full
python -B src/horizon_study.py smoke
python -B src/horizon_study.py full
python -B src/network_inputs.py smoke
python -B src/network_inputs.py full
python -B src/phase_checks.py smoke
python -B src/phase_checks.py full
python -B src/phase_study.py smoke
python -B src/phase_study.py full
python -B src/phase_memory.py smoke
python -B src/phase_memory.py full
python -B src/phase_service.py smoke
python -B src/phase_service.py full
python -B src/phase_audit.py smoke
python -B src/phase_audit.py full
python -B src/phase_pipeline.py smoke
python -B src/phase_pipeline.py full
python -B src/phase_limits.py smoke
python -B src/phase_limits.py full
python -B src/phase_bound.py smoke
python -B src/phase_bound.py full
python -B src/phase_interval_study.py smoke
python -B src/phase_interval_study.py full
python -B src/mesh_inputs.py smoke
python -B src/mesh_inputs.py full
python -B src/mesh_study.py smoke
python -B src/mesh_study.py full
python -B src/mesh_repair.py smoke
python -B src/mesh_repair.py full
python -B src/mesh_robust.py smoke
python -B src/mesh_robust.py full
python -B src/request_figures.py
python -B src/placement_table.py
python -B src/figures.py
```

`phase_tree.py` produces the two cut certificates and the forwarding instructions. `phase_network.py` forms the diagonal blocks directly from the public inputs; the shared-link studies use logical rotations. The optional regeneration of the independent rotation library uses pygridsynth 2.0.0. `phase_service.py` applies the test calendars to all seven plans and nine timing settings, in the order recorded in `policies` and `clocks`. The test records have axes draw, plan, clock. Average the twelve times before calculating each percentage reduction, then average over configurations. Plan 5 uses the minimum traffic. Compare clocks 5 and 7 to isolate tracked corrections and local starts. Compare plans 4 and 5 for the fixed-site traffic comparison, and compare with the minimum over plans 0 through 4 for the best traffic comparison. The four pilot calendars are kept separate from the twelve evaluation calendars. Traffic comparisons use the same inputs and topology. `phase_dispatch.py` verifies precedence during dispatch. The injection audit counts each edge calendar once. The matrix of pilot-selected times uses columns 0, 4 and 5 for the immediate schedules and 7 for the independent starts with tracked corrections.

For a clean replay, use an empty `results` directory alongside the supplied `data` and `src` directories. Follow the order shown: several tests need the preceding full calculation. Compare the new JSON digests with `SHA256SUMS` in the original download. Plotting reads the saved records. `placement_table.py` produces both main tables and the small-circuit supplemental tables. Contrasts use unrounded means. The accompanying journal supplement also provides the supplementary document and its LaTeX source.

## Main paper

`horizon_queue.py` uses relative lifetime counters and optimistic dependency depths. `horizon_study.py` compares the resulting schedules with the absolute-expiry queue in `paired_bank.py`. The one-slot schedule is checked operation by operation against `request_queue.py`. Fields in `changes` are in the order given by `fields`. Each row compares selective reservation against full reservation, a conservative depth calculation, and (at one slot) injection priority. Shifts are selective minus comparison in slots, summed over injections. `matched` aggregates these values. `saved` reports the mean and 95% interval for circuit-time savings over full reservation and conservative depth prediction. The 1,536 one-slot runs are shared with the one-slot analysis. `service_frontier.py` evaluates all eight deterministic actions on nonempty pair inventories and their feasible mixtures using exact fractions.

`request_queue.py` records releases by identifier, serves each identifier once per controller, and drains the reference after the last circuit operation. `paired_bank.py` reconstructs equal-memory departures with independent queues. `fixed_arrivals.py` holds arrival times and destinations common across policies. `request_study.py` measures delay against a fresh-pair reference and uses `queue_optimum.py` to check small schedules. `schedule_study.py` compares the two gate orders on separate streams. `service_summary.py` aggregates the paired contrasts. The denominators for late fractions are individual requests. Circuit-time changes use paired runs. The assignment comparison uses ratios of mean durations within each setting.

## Placement and aggregate service

`public_inputs.py` checks six larger circuits and their exact Toffoli expansions offline. Original and expanded files are in `data/large`, under the QASMBench license in `data/qasmbench/LICENSE`. URLs, revision and SHA-256 digests are recorded in `results/public_inputs_full.json`. The optional `--download` flag for retrieving missing source files requires requests. All normal reproduction commands use local files only.

`admission.py` checks the reduction to matching by enumeration, verifies the inventory invariant, and simulates concurrent service with backlogged destinations. Per-record methods are unrestricted, strict injection priority, zero deficit, and the integer allowance from service slack. Entries are completed gates, injections, reference injections, violating prefixes and peak deficit. These are frame totals. `mixed_service.py` contains the larger public-circuit replays. Its `methods`, `measures` and `comparisons` arrays specify all column orders. The mean ratio reduction uses six complete streams per circuit mapping and rate assignment. The supplementary completion-time table reverses the sign of the cost column. Injections are compared with the reference on the ready sets generated by each method.

`frontier.py` builds assignments from the five separately implemented decision procedures in `uniq_mapping.py`, `lar_mapping.py`, `chen_partition.py`, `chehimi_search.py` and `prielinger_search.py`. Section V of the supplementary results describes the interfaces and adaptations. The first three produce initial assignments. The last two use the same feasible set, score, seeds and evaluation limit as the joint search on the balanced partition. `joint_layout.py` constructs and evaluates candidates; `wire_exchange.py` recomputes the score after incremental exchanges. The `exact` entry refers to the eight-port configuration score before wire refinement. The `history` field contains search evaluations or accepted exchanges. The first twelve streams are exploratory comparisons of these unweighted designs.

`critical_path.py` weights gates using dependency slack. In `validation.py`, `portfolio` selects the best of six unweighted candidates using eight pilot streams; `critical` selects the unweighted joint design or one of its five reweighted layouts. The 32 new streams measure completion time. In `validation_full.json`, each `times` entry is a vector of integer slot counts. Table III uses 100 times one minus the ratio of the two within-setting means. The 48 settings at each width are equally weighted. `alternating.py` runs the depth comparison on separate draws. Its contrast numerator is the twice-updated design. `recount.py` uses only the Python standard library and reconstructs the selection from pilot durations, validates the group sizes and hashes and independently recalculates timing contrasts. The bootstrap uses common stream indices across circuits and repeat probabilities within each rate assignment. Reported intervals condition on the selected layouts and four rate assignments.

`design.py` computes 64-slot worst-case injection curves for each integer reserve. Each array is ordered by number of central positions, starting at zero. It also checks pathwise midpoint comparisons and enumerates four-slot arrival histories. The records contain base waiting time, saving, fractional upper bound, number of fractional positions, greedy and remote-count gains, and enumerated optima through 12 ports. For the 144 random graph experiments, the mean improvement over remote count is the arithmetic mean of `(gain-degree)/(base-degree)` times 100. The `dense` array separates the 15 complete graphs. The supplementary reserve figure uses the archived eight-port curves and the analytic isolated-gate saving of 0.8 times the mean geometric block length.

## Small-circuit supplementary results

`heldout.py` enumerates all layouts recovering at least half the available injection benefit. Each `masks` entry encodes equipped spokes by bits, with -1 for immediate service. The 24 training streams select the full and local search designs. The 96 independent test streams evaluate all designs. The best observed test layout gives the descriptive hindsight comparison. The same indices apply to all cases of the same width. `analytic_regret` measures percent excess time relative to the minimum test mean in each setting.

`calibration.py` holds the aggregate count law fixed for reserve sizing and estimates individual rates for placement. The first entry of `policies` is the reference ranking by remote gate count. Subsequent entries use equal, estimated and known link rates. In each deployment, the savings are the mean across circuits of the relative reduction in mean duration compared with this ranking. The 48 independent deployments per width form the sampling units for the percentile intervals in the supplementary calibration figure. The eight-port circuits use public arithmetic inputs. The 32-port parity circuits are generated in the script. Seeds are fixed separately for rates, refresh observations and test streams.

## Supplementary results

`blocks.py` enumerates complete count paths and optimizes their joint probabilities over all slot marginals. Its error is the largest marginal residual, dual violation, primal-dual difference or absolute discrepancy from the common quantile value. `persistence.py` checks repeated counts within blocks and evaluates geometric block lengths using the increment span. In Table I use coefficient zero and mean duration `1/(1-repeat)`.

`deadlines.py` compares the two-slot formula with exhaustive enumeration, then checks the marginal rule against every feasible capacity at 101 mixture weights. `allocation.py` uses separate generation registers. Fixed placements require one dedicated memory qubit per equipped endpoint and one at the hub. The primary estimates use `states`, `fixed_pairs` and `fixed_split`; `pooled_pairs` and `pooled_split` allow changing equipped endpoints each slot, and `all_spokes` has double the memory. For arithmetic circuits, `layout_totals` contains sums across streams in lexicographic combination order. For each pair layout subtract its total from the state total, divide by the immediate total and multiply by 100 for the percentage-point contrasts. The phase schedules use eight alternating or random matchings with a local layer per round.

`dependency.py` retains qubit order and explicit synchronization, releasing ready gates after their last prerequisite. The first trace of each design is also run with forced layer synchronization and checked against `allocation.py`. Each of the six settings uses 14 arithmetic cells. The aggregate arrays contain the time reductions for states, fixed pairs, split placement and the paired difference between fixed pairs and states. Supplementary Fig. 2 uses the layered arithmetic results; supplementary Table IV uses the dependency results. Both compare to immediate service under the corresponding timing model. Intervals resample complete streams, keeping all placements and circuits paired within each width.

`network.py` defines the switching graphs, matching and transport calculation. Each bit mask lists available inputs or links in ascending bit order. `certify.py` evaluates the inventory game for small restricted fabrics. It checks the pooled result independently at uniform yield, and also tests the single-lane assignment against offline matching on short traces. The `stationary_upper` field is an upper bound from one fixed adverse law; the reported robust intervals use `lower` and `upper`. The additional one-lane checks concern binary traces and varying deadlines. `scaling.py` performs the independent finite-horizon control checks and stationary inventory calculations. `erasure.py` adds binomial thinning. `imbalance.py` varies mean factory production relative to link supply. Numerical checks are floating-point comparisons, including residual checks on stationary and transport solutions.

`distributed.py` replays one circuit across four modules with block and cyclic assignments. Local gates occupy one slot. Each remote controlled-NOT consumes two spoke pairs before injection matching. Layers follow qubit order and barriers. Results include the placement, remote-gate counts, raw times, slots with overlapping demands, and grouped resampling estimates. Each policy is run on the same stream within a cell. These runs use a separate seed from the independent jobs.

`replay.py` handles job completion and the offline comparison. Numeric scenario identifiers index the ordered `cases` array in `certificate_full.json` starting from zero. For a fixed switch and supply process, all rules and workloads use the same simulated sequence for each replicate. Each saturation record appends the offline matching count after the five causal policies. The clocks use tenths of a slot; the column `local` is either 1 or 10. `analyse.py` resamples streams as blocks and reports percentages. Alternative solver versions can choose different optimal couplings under ties; the exact versions used are listed in the requirements.

`python -B src/figures.py` regenerates the editable SVG and PDF plots from the archived results without running simulations. Supplementary Fig. 1 uses scaling, erasure and persistence records. Main Fig. 1 has a separate diagrams.net source, `article/figures/switch.drawio`. After editing it, run `python -B src/schematic.py` with diagrams.net Desktop and Inkscape installed to export SVG, PDF and the LaTeX text overlay. The optional environment variables `DRAWIO` and `INKSCAPE` specify the executables. The exported files are included for direct compilation.

`sparse.py` generates fixed random and cyclic wiring for larger switches. Each trace uses the same initial pool inventory for its online and offline matches. The `deficits` field counts additional missing grants beyond the pooled loss. The `oldest` and `offline` fields record total missing grants, including that loss. Subtract `pooled` before comparing additional misses. Only links to input labels in the wiring are admitted; either age can be used. The horizon is 256 measured slots after twice the width in warmup slots. The preselection rule uses lowest-numbered survivors and links, then highest-numbered fresh inputs. The adaptive rule orders tokens by age and rotates the first input index each slot. The offline solution uses the open-source OR-Tools integer maximum flow algorithm. Every solution is checked against the capacity of its minimum cut. The smoke test also compares with an independent bipartite matching algorithm.
