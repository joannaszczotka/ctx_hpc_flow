# ctx_hpc_flow

This repository measures directed coupling between simultaneously recorded single units with the directed jitter-corrected cross-correlogram (CCG) of [Jia et al. 2022](https://doi.org/10.1016/j.neuron.2022.01.027) (Neuron 110:1585). The data are brain-wide Neuropixels recordings of single units in mice, several probes per session, in wake (W), NREM and REM sleep, with click, flash and puff stimuli. The project started from one question: does the wake direction of cortex-hippocampus coupling invert in REM sleep, with NREM alongside? It now covers brain-wide directed coupling between units and regions, and compares exogenous, stimulus-anchored activity with endogenous events, i.e., spontaneous cortical ensemble events.

## Getting started

- **Clone** with the submodule: `git clone --recurse-submodules <repository URL>` (after a plain clone, run `git submodule update --init`).
- **Python 3.11.** No environment file is tracked; install numpy, pandas, scipy, scikit-learn, pyarrow, xarray, zarr, matplotlib, networkx, numba, statsmodels, scikit-image, tifffile, threadpoolctl and pypdf, plus plotly for some notebooks.
- **Lab code.** The lab packages `wisc_ecephys_tools` and `ecephys` are needed only to re-read spike sortings and their unit properties (curation labels, waveform and quality metrics), in `flowccg/data.py`, `all_pairs.py`, `cell_type_flow.py`, `mono_pairs.py` and `unit_qc.py`; scripts read the spike caches in `outputs/` first.
- **Self-contained.** The standard cohort (the 28 mice on the standard 12–18 s stimulus schedule) is listed in `flowccg/cohort.py`, and the responder table read by `reliability_responders.py` and `responder_states.py` is in `outputs/responders/`. Every script and notebook runs from this repository, `outputs/` and the data below.
- **Data.** `DISCOFLOW_DATA_ROOT` points at the curated per-probe unit tables (`disco-per-cl/psths/<subject>_<experiment>_<probe>_perCL_avg.parquet`) and the trial tables (`<experiment>/<subject>/trial_info.csv`: one row per stimulus, with time, stimulus and scored state). `DISCOFLOW_NOBAK` points at the LFP (`<experiment>/<subject>/scoring_lfp.zarr`, `<probe>.lf.zarr`), needed only by the scripts that read LFP (theta, ripples, P-waves, cortical LFP at endogenous events). Both default to the lab's shared mounts; `bert_pons_signal.py`, `bert_pwaves.py` (and `pwave_examples.py` through it) and `endogenous_lfp_local.py` set the LFP root in the code.
- **Allen atlas.** Divisions, layers and positions come from the Allen CCFv3 25 µm files in `~/.brainglobe/allen_mouse_25um_v1.2` (`structures.csv`, `annotation.tiff`), read directly.
- **Outputs.** `outputs/` is git-ignored, as are data files (`*.npz`, `*.parquet`, `*.pdf`, `*.png`, ...); `outputs/all_pairs/` and `outputs/all_pairs_j50/` are links to a shared data volume. Spike times are cached per probe in `outputs/cache/` and `outputs/cache_extra/`; the sortings are read only when the cache lacks a unit.
- **Running.** `python scripts/<name>.py`, from the repo root. Each script's docstring describes its inputs, outputs and method and, for most scripts, gives the exact run line; its flags are in the `argparse` block of `main()` (many take `--only`, some `--force`) and its `CTXFLOW_*` variables near the top of the file. Most scripts take `--workers`; about a third of these (among them `all_pairs.py`, `fast_edges.py` and both `detect_*` scripts) skip sessions whose outputs exist, and the others recompute every session on each run.
- **Long jobs** run at low priority under `ctxflow_*` process names, through interpreter symlinks in `outputs/bin/`:

```bash
mkdir -p outputs/bin outputs/region_pairs
ln -s "$(command -v python)" outputs/bin/ctxflow_regpairs     # with the Python 3.11 environment active
NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=2 nice -n 19 ionice -c3 \
    outputs/bin/ctxflow_regpairs -B scripts/region_pairs.py --workers 8 > outputs/region_pairs/run.log 2>&1
```

## Repository layout

| Folder | Contents |
|---|---|
| `flowccg/` | Shared library: the estimator, data loading, the standard cohort, population CCGs, module clustering, ripples, theta, UP states |
| `scripts/` | Analysis scripts; most write one `outputs/<folder>/`, and several also serve as helper modules for others (`brain_graph_atlas.py` only as a module) |
| `notebooks/` | Figures and summaries built from `outputs/`; all but `brain_graph_atlas.ipynb` are committed with their stored outputs |
| `checks/` | Tests of the estimator against the upstream code and against a brute-force recomputation |
| `upstream/modular_network/` | Jia et al.'s published code, a git submodule kept for reference |
| `outputs/` | Git-ignored results, one folder per analysis, plus spike caches (`cache/`, `cache_extra/`) and process-name links (`bin/`) |

## Method in brief

- **Correlogram.** 1 ms bins and, in the main runs, 1 s trials (T = 1000 bins); CCGs by FFT. The jitter term is the analytical PSTH-jitter expectation (Harrison and Geman 2009; a port of Smith's `jitter.m`) for a jitter window of L ms, with one PSTH per condition from all of its trials. Corrected CCG = trial mean of (raw − jitter) / (θ(τ) · √(fr_a · fr_b)), with θ(τ) = T − \|τ\| and rates in Hz, as upstream.
- **Directed weight.** Mean corrected CCG over lags 1…w ms minus the mean over −w…−1 ms, with w = 13, 25, 50, 100 for L = 25, 50, 100, 200 ms. Folder names call 25 ms fast, 100 ms mid and 200 ms slow.
- **Sign.** `ccg[a, b, τ]` is the trial mean of Σ_t a(t)·b(t + τ), so τ > 0 means b fires after a, and a positive weight means the first unit or population of the pair leads (unit i of pair (i, j) in the all-pairs files; cortex in the cortex × hippocampus population pairs). Upstream's `xcorrfft` uses the opposite sign.
- **States.** Scored per stimulus (`state` in `trial_info.csv`): W, N (NREM) and R (REM) in the main runs; IS (intermediate state between NREM and REM), D (drowsy) and arousal trials ("Arousal from N", "Arousal from R") in a few analyses (e.g., `all_pairs.py --supp`); quiet and active wake (Wq, Wa) and NREM UP states (Nup) in the pattern and endogenous event analyses.
- **Trials.** A stimulus-free window is the gap between two consecutive same-state stimuli 12–18 s apart, trimmed by 2 s at each end and cut into 1 s pseudo-trials. A stimulus trial is the 1 s after onset; a condition is one stimulus type in one state, never pooled. For click, puff and `fast_isi_click` (clicks at a short inter-stimulus interval), spikes in [195, 220) ms are zeroed to remove the stimulus-offset switching transient.
- **Blocks and halves.** A block is one stimulus-free window or 4 consecutive trials of a condition. `all_pairs.py` stores each block's exact contribution d to every pair's weight, so the weight over any set S of blocks (a state, condition, subset or half) is Σ_S d / n_S / √(fr_i · fr_j) / w, with n_S = Σ_S `ntr` the number of 1 s trials in S and fr = Σ_S spikes / n_S (Hz). Odd and even halves are alternating blocks.
- **Units.** Curated single units (sorting quality "good") from the per-probe unit tables, all regions, standard cohort; pairs within a session, across and within probes. `all_pairs.py` applies no rate cut; later scripts set their own (e.g., ≥ 0.5 Hz). Cortex-hippocampus scripts group units by regional label, brain-wide scripts by Allen division and hippocampal subfield.
- **Connection rules.** Top 1 % (default): both units ≥ 0.5 Hz, and the pair in the top 1 % of \|weight\| in both odd and even blocks with the same sign (top-1 % pairs with opposite signs give the noise count); stimulus-free W and NREM counts are also recomputed on REM-matched window subsets. Jia et al.: both units > 2 Hz and \|weight\| > 1e-6 on all blocks. The leader is the unit that fires first.
- **Modules.** Jia et al.'s clustering: standardize, PCA to 80 % of the variance, k-means (k = 3) run 100 times, Ward linkage of the co-clustering matrix; clusters named driver, weak and driven by mean outgoing weight.

## Core pipeline: brain-wide unit pairs

Most analyses start from one pass over every unit pair of every session. Run the steps in this order.

| Step | Script | What it does | Output (`outputs/<folder>/`) |
|---|---|---|---|
| 1 | `all_pairs.py` | Block terms of every unit pair: W, NREM and REM stimulus-free windows and 4-trial blocks per stimulus type × state, 25 and 200 ms; extra passes write the folders below; also helper (`spikes_for()`, the spike-cache loader) | `all_pairs/` and the folders below |
| 2 | `notebooks/all_pairs_peek.ipynb` | Its setup cell condenses the session files into the summary cache that several notebooks read | `all_pairs_summary/` |
| 3 | `fast_edges.py` | Connection sets per session and condition, by rule (`CTXFLOW_EDGE_RULE`), timescale (`CTXFLOW_EDGE_L`) and source (`CTXFLOW_EDGE_SRC=events`, after step 6). Its `<session>_units.parquet` (region, subfield, division, layer, depth) is the unit-label table of many later scripts | `fast_edges/`, `mid_edges/`, `slow_edges/`, their `_jia` versions, `event_*_edges*/` |
| 4 | `region_pairs.py`, `division_weights.py` | Mean weight over all unit pairs with both units ≥ 0.5 Hz, no connection rule: `region_pairs.py` per region pair and division pair, stimulus-free; `division_weights.py` per division pair, stimulus-free and per stimulus (labels from step 3) | `region_pairs/`, `division_weights/` |
| 5 | `brain_modules.py` | Jia et al. driver, weak and driven modules of each session's brain-wide weight matrix per state (stimulus-free), at 25 and 200 ms, against shuffled matrices | `brain_modules/` |
| 6 | `detect_endogenous_events.py` (`CTXFLOW_ENDO_ALL=1`), `detect_persistent_events.py`, `persistent_event_edges.py` | The endogenous event sets and their connection sets, needed by the endogenous event passes of steps 1 and 3 and by the atlas; described under Endogenous events. Needs `sequence_raster.py` (after `theta_pairs.py`) and `slow_edges/` | `endogenous_events_all/`, `persistent_events/`, `event_edges_*/`, `event_weights/` |
| 7 | `brain_graph_positions.py` (helper) | Places each unit at a random point inside its own Allen region in one atlas space, and stores the brain outline | `brain_graph/` |
| 8 | `brain_graph_atlas.py` (helper), `brain_graph_atlas_pdf.py` | The helper draws each source region's connections on a 3D brain and a ring of regions; the PDF lays these maps out over timescales, conditions, divisions and states (`--rule top1` or `jia`); its cover uses a `pair_matrix_example.py` matrix | `brain_graph_atlas/` |
| 9 | `planted_connections_sim.py` (check), `event_onset_latency.py` | Synthesis inputs: recovery of planted directed connections by both rules on a synthetic population (`planted_connections_sim.py`), and region rates around persistent endogenous event onsets (`event_onset_latency.py`; `--stim`: around click, flash and puff) | `planted_sim/`, `event_onset_latency/` |
| 10 | `brain_graph_synthesis.py`, `merge_atlas_synthesis.py` (helper) | Per-mouse region-pair direction indices across rules, timescales, conditions and states, rendered as synthesis pages; the merge puts them in front of an atlas PDF (`--out`) | `brain_graph_synthesis/`, `brain_graph_atlas/` |

### Where to find each jitter and rule

Folders named `all_pairs*` (except the notebook cache `all_pairs_summary/`) hold every unit pair with no connection rule; folders named `*_edges*` hold connection sets.

| Folder | Jitter (ms) | Contents | Made by |
|---|---|---|---|
| `all_pairs/` | 25, 200 | Block terms (`free_d<L>`, `stim_d<L>`), spikes and trials per block, block labels, unit table | `all_pairs.py` |
| `all_pairs_j50/`, `all_pairs_j100/` | 50; 100 | The same at other jitter windows | `all_pairs.py`, `CTXFLOW_ALLPAIRS_LS=50` or `100` |
| `all_pairs_pos/` | 25, 200 | Positive-lag (after-zero) part of every term; with `all_pairs/`, before = pos − main, which tells an excess after zero from a deficit before | `all_pairs.py`, `CTXFLOW_ALLPAIRS_SIDE=pos` |
| `all_pairs_events/`, `all_pairs_events_pos/` | 25, 100, 200 (set with `CTXFLOW_ALLPAIRS_LS`) | Persistent endogenous events as condition `event` (1 s after onset, 4 per block) | `all_pairs.py`, `CTXFLOW_ALLPAIRS_EVENTS=1` (after the endogenous event detectors; `_pos` with `CTXFLOW_ALLPAIRS_SIDE=pos`) |
| `all_pairs/arousal_is_d/` | 25, 200 | IS and D windows; stimulus trials scored as arousal from N or R, IS or D | `all_pairs.py --supp` |
| `response_window/all/` | 25 | 200 ms trials: 0–200 ms after onset, and 200 ms stimulus-free pseudo-trials | `response_window_pairs.py --all` |
| `event_weights/` | 25, 100, 200 | Every pair's weight on 600 ms trials around persistent endogenous events and matched moments; keys `<cond>\|<state>\|<half>\|L<L>`, half = odd, even or all | `persistent_event_edges.py` |
| `region_pairs/` | 25, 50, 200 | Region-pair and division-pair mean weights, stimulus-free | `region_pairs.py` |
| `division_weights/` | 25, 100, 200 | Division-pair mean weights, stimulus-free and per stimulus | `division_weights.py` |

| Connection sets | Top 1 % rule | Jia et al.'s rule |
|---|---|---|
| Stimulus-free and stimuli, 25 / 100 / 200 ms (`fast_edges.py`) | `fast_edges/`, `mid_edges/`, `slow_edges/` | `fast_edges_jia/`, `mid_edges_jia/`, `slow_edges_jia/` |
| Persistent endogenous events as a condition, 1 s after onset (`fast_edges.py`, `CTXFLOW_EDGE_SRC=events`) | `event_fast_edges/`, `event_mid_edges/`, `event_slow_edges/` | the same names with `_jia` |
| Persistent endogenous events vs matched moments, 600 ms trials (`persistent_event_edges.py`) | `event_edges_L25/`, `event_edges_L100/`, `event_edges_L200/` | `event_edges_jia_L25/`, `event_edges_jia_L100/`, `event_edges_jia_L200/` |

`fast_edges.py` writes `_edges` (one row per connection), `_tested`, `_counts` and `_units` parquet files per session; the `event_edges*` folders hold `_edges` and `_units`. `persistent_event_edges.py` variants add `_pre`, `_post`, `_origA` or `_origP` to the folder names (e.g., `event_edges_pre_L200/`). There are no connection sets at 50 ms.

## Analyses by theme

### Cortex-hippocampus

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `pilot_one_probe.py` | Pilot: jitter-corrected CCGs of every cortex × hippocampus unit pair on one probe per state (full, REM-matched, odd/even), 25 ms; shown in `pilot_one_probe.ipynb` | `pilot/` |
| `cohort_population_ccg.py` | Cortex × hippocampus population CCG sums per stimulus-free window, probe, state and jitter (25–200 ms), with area and subfield populations; also writes the cohort probe list and spike cache; shown in `cohort_population_ccg.ipynb` | `cohort/`, `cache/` |
| `cohort_pair_ccg.py` | CCGs and directed weights of every cortex × hippocampus unit pair on the cohort probes, stimulus-free, with odd/even halves, 25 and 200 ms; shown in `cohort_pair_ccg.ipynb` | `pairs/` |
| `cohort_stim_pair_ccg.py` | The same on stimulus trials in Jia et al.'s design (1 s before and after onset, per stimulus type × state), plus W and NREM on REM-sized subsets; shown in `stim_pair_ccg.ipynb` | `stim_pairs/` |
| `cohort_module_ccg.py`, `jia_modules_cluster.py` | Per-probe weight matrices of cortical and hippocampal units on stimulus trials, clustered into Jia et al. modules per state and window against pair-shuffled nulls (`--responsive`: responsive units only); shown in `overview_modules_ripples.ipynb` | `modules/` |
| `unit_responsiveness.py` | Stimulus responsiveness, analogous to Jia et al.'s unit selection, of every cohort cortical and hippocampal unit: post- vs pre-stimulus wake rates per stimulus type; shown in `stim_pair_ccg.ipynb` | `responsive/` |
| `nrem_ripple_ccg.py` | NREM sharp-wave ripples from the CA1 LFP, validated by CA1 population bursts (`--revalidate` re-tests them), and ripple-aligned vs ripple-free cortex × hippocampus population and pair CCGs; shown in `overview_modules_ripples.ipynb` | `ripples/` |
| `cross_probe_rsp.py` | Directed weights between cortical units (RSP by default, `--areas nonRSP` or `all`) and hippocampal units on other probes of the session, with a clock check between probes; shown in `overview_modules_ripples.ipynb` | `xprobe/` |
| `nrem_upstate_ccg.py` | NREM UP onsets from half of the cortical units; UP-aligned and all-NREM population CCGs of the other half with hippocampus, CA1 and DG; shown in `nrem_upstate_ccg.ipynb` | `upstates/` |
| `nrem_rem_transitions.py`, `is_gaps.py` | Cortex × hippocampus population CCGs and hippocampal theta/delta per stimulus-free gap around REM entries and exits, and per gap classed by its bounding states (N-N, N-IS, IS-IS, IS-R, R-R); shown in `nrem_rem_transitions.ipynb` | `transitions/`, `is_gaps/` |
| `window_theta.py` | Hippocampal theta/delta of every stimulus-free window of the cohort runs, one row per population CCG block of `cohort/`; shown in `wake_theta_split.ipynb` | `wake_theta/` |
| `rem_theta_phase.py` | Theta phase locking of cohort cortical and hippocampal units and populations per state, spike-spike theta coherence, and each session's theta band (`theta/sessions.csv`, read by the later theta scripts); shown in `rem_theta_phase.ipynb` | `theta/` |
| `theta_pairs.py` | Brain-wide theta locking of every unit and a theta-only prediction of each pair's weight, against split-half reliability; also helper (division and subfield labels, theta band); shown in `rem_theta_phase.ipynb` | `theta_pairs/` |
| `theta_cycles.py` | Within-cycle and across-cycle firing order of cortical, hippocampal and thalamic unit pairs on hippocampal theta, in REM and active wake; shown in `rem_theta_phase.ipynb` | `theta_cycles/` |
| `ctx_hpc_peak_trough.py` | Splits each cortex-hippocampus weight into its after-zero and before-zero sides (needs `all_pairs_pos/`) to classify it as peak-led or trough-led (atlas version: `ccg_shape_check.py`) | `ctx_hpc_peak_trough/` |

### Cortical areas and layers

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `cortex_area_pops.py`, `area_pops_stim.py` | CCG sums between cortical area populations, stimulus-free, per state, 25 and 200 ms (`--hpc`: with hippocampal subfield populations); `area_pops_stim.py`: the same on stimulus trials per stimulus type; shown in `cortex_areas.ipynb` | `cortex_areas/`, `area_pops_hpc/`, `area_pops_stim/` |
| `allen_area_centres.py`, `dorsal_cortex_map.py` | Helpers: Allen CCFv3 centers of 20 cortical areas (read by `endogenous_origin.py`, `event_flow.py` and `cortex_areas.ipynb`) and a dorsal-view map for drawing values per area; both used in `main_figs_designer.ipynb` | `cortex_areas/` |
| `cortical_gradient.py` | Front-to-back timing per cortical area against its AP position: UP-onset latencies (NREM, REM) and wake response latencies to click, flash and puff; `--window`: anterior-to-posterior 0–200 ms weights; shown in `cortical_gradient.ipynb` | `cortical_gradient/` |
| `laminar_ccg.py` | Directed weight between supragranular (L1, L2/3) and infragranular (L5, L6) units within each cortical population, stimulus-free, per state and timescale, against permuted layer labels | `laminar_ccg/` |
| `laminar_onset.py` | Supragranular vs infragranular half-rise times within each population at its own endogenous events (two folds) and after click, flash and puff, per state | `laminar_onset/` |

### Thalamus, basal ganglia and brainstem

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `thal_driver.py` | Each thalamic unit's mean directed weight onto all isocortical, SSp and visual (VIS*) units, per state and condition (stimulus-free; click, flash, puff), 25 and 200 ms, with nucleus classes; shown in `brain_modules_hierarchy.ipynb` | `thal_driver/` |
| `thalamus_upstate.py` | Thalamic and other units' timing at NREM UP onsets and ends, with UP onsets detected from cortical, thalamic, hippocampal or midbrain units; shown in `brain_sequence.ipynb` | `thalamus_upstate/` |
| `subcortical_theta.py` | Theta locking of septal, anterior thalamic, reuniens and supramammillary units, and their population directed order with hippocampus, cortex and RSP, per state; shown in `subcortical_theta.ipynb` | `subcortical/` |
| `cp_snr_states_events.py` | CP and SNr unit firing across W, NREM and REM and around persistent endogenous events in each state; shown in `endogenous_event_definitions.ipynb` | `cp_snr/` |
| `snr_sc_pairs.py` | SNr-to-SC unit pairs classed as suppressed or excited from the fast CCG side after the SNr spike (needs `all_pairs_pos/`), and their changes before posterior persistent endogenous events; shown in `endogenous_event_definitions.ipynb` | `snr_sc_pairs/` |
| `snr_unit_subsets.py` | Changes of SNr and other midbrain units before isolated persistent endogenous events, W and REM, with stimulus-response classes (run after `snr_sc_pairs.py`); shown in `endogenous_event_definitions.ipynb` | `snr_unit_subsets/` |
| `snr_sc_chain.py` | SNr, SC, LP and cortical population traces around posterior and other persistent endogenous events, and around SNr pauses and surges; shown in `endogenous_event_definitions.ipynb` | `snr_sc_chain/` |
| `subcortical_triggers.py` | Cortex and stimulus-excited or stimulus-paused SNr, SC and LP populations around endogenous and exogenous onsets, W and REM | `subcortical_triggers/` |
| `bert_pwaves.py` | Pontine P-waves in REM, and an NREM sample, on the cohort's one pontine probe, with each wave's hippocampal theta phase and the REM mean waveform; shown in `main_figs_designer.ipynb` | `pwaves/` |
| `bert_pons_signal.py`, `bert_pwaves_states.py` | Pontine LFP and common-mode signal over both recordings of that probe, then P-waves in W, NREM and REM with SNr, pontine and cortical firing, endogenous events and stimuli around them | `pwaves/`, `pwaves_states/` |

### Network structure, sequences and reliability

A plane is a two-dimensional rotational component of the antisymmetric unit-by-unit weight matrix, in which each unit has an angle (its place in a sequence) and a radius (`skew_structure.py`).

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `reliability_distance.py`, `reliability_responders.py` | Split-half reliability of pair weights against probe, depth separation and region (W, NREM); and for co-responsive vs non-responsive wake pairs, evoked vs spontaneous, per stimulus type; shown in `key_findings.ipynb` | `reliability_distance/`, `reliability_responders/` |
| `responder_states.py` | Wake stimulus responders followed into NREM and REM stimulus-free activity: pair reliability, rate-matched controls and plane structure of the responder subnetwork; shown in `key_findings.ipynb` | `responder_states/` |
| `cross_state_pairs.py` | Share of each state's reproducible pair order that other states share (split-half correlations), by division and subfield pair, with theta-phase predictions; shown in `rem_theta_phase.ipynb` | `cross_state/` |
| `skew_structure.py` | Cross-validated plane decomposition of the antisymmetric unit-by-unit weight matrix per state and timescale, with unit angles and radii, on chosen sessions (`--sessions`); shown in `structure_pilot.ipynb` and `key_findings.ipynb` | `skew_structure/` |
| `connectome_flow.py` | Gradient and cyclic (Hodge) parts of each state's directed connectome, rotation rates of population activity, and the matrix scored as a generator of population activity | `connectome_flow/` |
| `graph_states.py` | Graph measures of the connection graphs per state (trophic incoherence, motifs, communities, rich club, hubs) against degree-preserving shuffles; shown in `graph_states.ipynb` | `graph_states/` |
| `ccg_shape_check.py` | Check: the full 200 ms jitter-corrected CCG of every atlas connection, to tell peak-led from trough-led weights (cortex-hippocampus version: `ctx_hpc_peak_trough.py`); shown in `ccg_shape_check.ipynb` | `ccg_shape_check/` |
| `sequence_raster.py` | Each unit's lead/lag rank and its angle in the first REM plane, from the weights, with held-out UP-onset and theta-phase profiles and wake PSTHs; its `<session>_units.parquet` is read by many later scripts; shown in `brain_sequence.ipynb` | `sequence_raster/` |
| `sequence_matrix.py`, `sequence_stereotypy.py` | The weight-derived unit order tested on held-out data: pair weights binned by both units' positions, and its match to first spikes at single NREM UP onsets and REM theta cycles; shown in `brain_sequence.ipynb` | `sequence_matrix/`, `sequence_stereotypy/` |
| `residual_structure.py`, `line_loop.py` | Share of reproducible weight structure explained by unit timing (UP-locked profiles, theta tuning) and low-rank planes (`residual_structure.py`), or by the NREM rank order (line) and REM theta-phase loop (`line_loop.py`); shown in `brain_sequence.ipynb` | `residual_structure/`, `line_loop/` |
| `rem_episodes.py` | Agreement of pair weights and unit mean weights between stimulus-free gaps within vs across REM episodes, with NREM as control; shown in `brain_sequence.ipynb` | `rem_episodes/` |

### Synaptic-scale coupling and synchrony

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `dg_ca3_ccg.py`, `mono_pairs.py` | Direction checks of the estimator: CCGs and weights of DG-to-CA3 pairs (a known one-way pathway), and putative monosynaptic pairs (sharp 1–4 ms peaks) with leader cell type and weight sign; shown in `overview_modules_ripples.ipynb` | `direction/` |
| `transmission_states.py` | Putative monosynaptic links between nearby same-probe units, from pooled-state CCGs against a partially hollow Gaussian baseline, and their spike transmission per state; shown in `brain_sequence.ipynb` | `transmission_states/` |
| `transmission_controls.py` | The same links in matched conditions (NREM UP states only, quiet vs active wake) and by presynaptic interval; also helper: `state_epochs()` defines W, Wq, Wa, N, Nup and R for many scripts | `transmission_controls/` |
| `synchrony_states.py` | Fast (1–3 ms) and broad synchrony of same-probe pairs 25–1000 µm apart per state, from raw CCGs against a hollow-Gaussian baseline | `synchrony_states/` |

### Population patterns

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `pattern_recurrence.py` | How long stimulus-free population patterns hold, whether they recur later and whether conditions share them, against shuffled controls | `pattern_recurrence/` |
| `pattern_dwell.py` | Hold curves, dwell times and update rates of stimulus-free patterns against shifted controls and the wake evoked response (`CTXFLOW_DWELL_POP` restricts to one division); also helper (`binned_t()`, `unitise()`); shown in `key_findings.ipynb` | `pattern_dwell/`, `pattern_dwell_<division>/` |
| `pattern_peaks.py` | Persistence of the population pattern at spontaneous rate peaks, with matched peak counts and shuffled controls (`CTXFLOW_PEAKS_POP` restricts to one division); also helper (`find_peaks()`); shown in `key_findings.ipynb` | `pattern_peaks/`, `pattern_peaks_<division>/` |
| `peak_drivers.py` | Peri-peak profiles and half-rise latencies of held-out divisions around spontaneous cortical rate peaks detected from half of the cortical units; also helper (`peri()`, `half_rise()`) | `peak_drivers/` |
| `spont_cosine.py` | Cosine retention of cortical population vectors around spontaneous co-activation peaks (cosine of each later vector to the peak vector), per region × probe population and condition; also helper (`smooth()`, `find_peaks()`); shown in `key_findings.ipynb` | `spont_cosine/` |
| `evoked_template_match.py` | Wake evoked population templates matched by cosine to stimulus-free population vectors in W, NREM UP states and REM | `evoked_template_match/` |
| `dropout_qc.py` | Check for recording dropouts: windows in which one probe's whole population falls silent, and whether other probes are silent at the same time | `dropout_qc/` |
| `update_measure_validation.py` | Check: candidate pattern-persistence measures on synthetic populations with discrete, drifting or no pattern updating | `update_measure_validation/` |

### Endogenous events

Endogenous events (`detect_endogenous_events.py`) are peaks of a cortical population's co-activation above the 99.9th percentile of a shifted-unit null, ≥ 300 ms apart; persistent endogenous events (`detect_persistent_events.py`) are co-activation above the 99th percentile for ≥ 200 ms, in NREM only inside UP states. A population is one cortical area on one probe, with units firing ≥ 1 Hz in W and REM. Both detectors also draw matched control moments.

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `detect_endogenous_events.py` | Endogenous events in stimulus-free W, NREM UP states and REM, with persistence scores; two folds by default (half of each population detects, half is held out) or all units (`CTXFLOW_ENDO_ALL=1`); shown in `endogenous_event_definitions.ipynb` and `main_figs_designer.ipynb` | `endogenous_events/`, `endogenous_events_all/` |
| `detect_persistent_events.py` | Persistent endogenous events on the all-units populations, with matched control moments and NREM UP states; the set that most analyses aligned to endogenous event onsets use; shown in `endogenous_event_definitions.ipynb` | `persistent_events/` |
| `endogenous_rate_matched.py` | Endogenous event rates re-detected from 10-unit random subsets of each population, comparable across areas and states; shown in `main_figs_designer.ipynb` | `endogenous_rate_matched/` |
| `endogenous_persistence.py` | Cosine retention of each endogenous event's pattern after its peak, and of control moments, against a unit-shuffle floor (`CTXFLOW_ENDO_ALL=1`: all-units endogenous events) | `endogenous_persistence/`, `endogenous_persistence_all/` |
| `persistent_event_stability.py`, `persistent_event_cosine.py` | Pattern retention inside persistent endogenous events vs random moments: with the script's own detection (`persistent_event_stability.py`, shown in `endogenous_event_definitions.ipynb`) and on the final `persistent_events/` set (`persistent_event_cosine.py`) | `persistent_event_stability/`, `persistent_events/` |
| `endogenous_drift.py` | Drift rate of a population's held-out pattern per state (10 ms to 4 s), anchored at endogenous events, random moments and strength-matched moments | `endogenous_drift/` |
| `endogenous_ccg.py` | Directed weights from each outside unit to a population's held-out units on trials aligned to endogenous events and control moments, W and REM, 25–200 ms (`CTXFLOW_ENDOCCG_WIN=long`, `CTXFLOW_ENDOCCG_SPLIT=persist`) | `endogenous_ccg/`, `endogenous_ccg_long/`, `endogenous_ccg_persist/` |
| `leader_enrichment_ccg.py` | Leader score of each outside unit from CCGs aligned to endogenous events vs control moments (`CTXFLOW_LEADER_SPLIT=persist` or `decay`: subsets of endogenous events); shown in `main_figs_designer.ipynb` | `leader_ccg/`, `leader_ccg_persist/`, `leader_ccg_decay/` |
| `persistent_event_edges.py` | Every pair's weights and connections (both rules) on 600 ms trials around persistent endogenous event onsets and matched moments, 25, 100 and 200 ms (variants: `CTXFLOW_EVT_WINDOW`, `CTXFLOW_EVT_ORIGIN`); drawn in the atlas | `event_edges_L*/`, `event_edges_jia_L*/`, `event_weights/` |
| `endogenous_pair_edges.py` | Earlier version of the same on the all-units endogenous events (400 ms trials, 25 and 200 ms) with a persistence split (`events_persist` conditions); writes the same folders as `persistent_event_edges.py`; shown in `brain_graph_atlas.ipynb` | `event_edges_L25/`, `event_edges_L200/`, `event_edges_jia_L*/`, `event_weights/` |
| `endogenous_origin.py` | Where endogenous events start: split-half reliability of held-out units' latency order, and timing asymmetry between area populations against jittered copies; shown in `main_figs_designer.ipynb` | `endogenous_origin/` |
| `leader_cells.py` | One table of held-out units' endogenous event latencies with leader flag (earliest third), layer, waveform class and firing rate; shown in `key_findings.ipynb` and `main_figs_designer.ipynb` | `leader_cells/` |
| `driver_screen_split.py` | Each unit's pre-onset rate change and latency around endogenous events vs control moments, selected and timed on separate halves of the endogenous events; shown in `main_figs_designer.ipynb` | `driver_screen_split/` |
| `rem_driver_screen.py` | Every unit's rate change before and after endogenous events vs control moments, W and REM, with latencies; shown in `key_findings.ipynb` | `rem_driver_screen/` |
| `event_drivers.py`, `event_predict.py` | Held-out divisions around endogenous events detected from half of each cortical population: jitter-corrected firing profiles and latencies (`event_drivers.py`, shown in `key_findings.ipynb`), and ROC areas of their preceding firing against nearby control moments (`event_predict.py`) | `event_drivers/`, `event_predict/` |
| `event_flow.py` | Half-rise latencies of cortical areas around endogenous events against their signed and absolute AP distance from the detecting population, against shuffled times; shown in `key_findings.ipynb` | `event_flow/` |
| `onset_region_timing.py`, `event_first_mover.py` | Each region's firing trace and half-max rise time at persistent endogenous event onsets vs matched onsets (`onset_region_timing.py`, shown in `endogenous_event_definitions.ipynb`), and its onset at single persistent endogenous events vs pooled cortex (`event_first_mover.py`, from the `_trials` files of `persistent_event_edges.py`) | `onset_region_timing/`, `event_first_mover/` |
| `event_suspects.py`, `event_suspects_by_area.py` | Units with pre-onset ramps and the first region to rise (or dip) at each persistent endogenous event; the `_by_area` variant groups them by the detecting cortical area; the first is shown in `endogenous_event_definitions.ipynb` | `event_suspects/`, `event_suspects_area/` |
| `event_slow_ramps.py` | Unit and region firing change in the 1.5 s before isolated persistent endogenous events, W and REM; also helper: the shared rule for isolated persistent endogenous events | `event_slow_ramps/` |
| `onset_timing_ca1_ctx.py` | Ramps of hippocampal, subcortical and cortical groups over the 2 s before isolated persistent endogenous events, and per-mouse ramp timing (`--summary`) | `onset_timing/` |
| `event_hpc_through.py` | CA1, DG, CA3 and subiculum firing through and after isolated persistent endogenous events, onset- and offset-aligned, W and REM | `event_hpc_through/` |
| `endogenous_theta.py` | Hippocampal theta phase and amplitude at every endogenous event and control moment, in W, NREM UP states and REM; shown in `main_figs_designer.ipynb` | `endogenous_theta/` |
| `event_theta_ramp.py`, `event_beyond_theta.py` | Hippocampal theta amplitude, theta frequency, theta/delta and CA1/DG firing changes before isolated persistent endogenous events; then each region's pre-onset change beyond what the theta change predicts (run second) | `event_theta_ramp/`, `event_beyond_theta/` |
| `theta_freq_predict.py`, `ca1_burst_theta.py` | Whether hippocampal theta frequency, or CA1 population bursts with theta held fixed, predict upcoming persistent endogenous event onsets: per-moment tables, then logistic fits (`--fit`) | `theta_freq_predict/`, `ca1_burst_theta/` |
| `endogenous_lfp.py`, `endogenous_lfp_local.py` | Superficial and deep cortical scoring LFP around endogenous events and control moments, and locally re-referenced LFP on the detecting population's own channels; shown in `main_figs_designer.ipynb` | `endogenous_lfp/`, `endogenous_lfp_local/` |
| `endogenous_laminar.py` | Superficial vs deep layer firing and laminar CCG weights around endogenous events and control moments (`CTXFLOW_ENDOLAM_PHASE=prepost`: before and after separately; see also `laminar_onset.py`) | `endogenous_laminar/`, `endogenous_laminar_prepost/` |

### Exogenous responses and exogenous vs endogenous

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `stim_modules.py` | Jia et al. modules on stimulus trials per stimulus type (W and NREM, 25 ms), cross-validated against held-out evoked blocks and matched spontaneous activity; also helper (`matrix()`, `take_windows()`); shown in `fast_scale_overview.ipynb` and `key_findings.ipynb` | `stim_modules/` |
| `matrix_contrast.py` | Module block structure of wake evoked vs spontaneous weight matrices per stimulus type; shown in `key_findings.ipynb` | `matrix_contrast/` |
| `response_window_pairs.py` | Fast (25 ms) block terms of all unit pairs on 0–200 ms stimulus trials and 200 ms stimulus-free stretches, for three example sessions (`--stim flash` or `puff`) or all sessions (`--all`); shown in `fast_scale_overview.ipynb` | `response_window/` |
| `window200_flow.py` | Fast weights in the 0–200 ms window (from `response_window_pairs.py --all`) vs spontaneous activity, by division pair and along visual and somatosensory routes, with shared region-pair order; shown in `response_window_flow.ipynb` | `window200_flow/` |
| `window200_modules.py` | Jia et al. modules and reproducible fast connections on the 0–200 ms window of wake stimulus trials (same input); shown in `fast_scale_overview.ipynb` | `window200_modules/` |
| `arousal_pairs.py` | Weights on stimulus trials that wake the mouse from NREM vs matched NREM and wake trials of the same stimulus (needs `all_pairs.py --supp`); shown in `arousal_trials.ipynb` | `arousal_pairs/` |
| `stim_drivers.py` | Stimulus-locked, baseline-normalized firing profiles and latencies per division, state and stimulus type, trial-matched across states (the stimulus counterpart of `event_drivers.py`) | `stim_drivers/` |
| `stim_vs_spont_events.py` | Stimulus-evoked cortical co-activation per region × probe population, state and stimulus, beside the threshold an endogenous event must clear in the same populations; shown in `key_findings.ipynb` | `stim_vs_spont_events/` |
| `exogenous_leaders.py` | Response latencies to click, flash and puff of the held-out units of endogenous event populations, with split-half reliability of their order; shown in `main_figs_designer.ipynb` | `exogenous_leaders/` |
| `exo_endo_map.py` | Unit and region PSTHs, window responses and latencies computed identically for flash, click, puff and persistent endogenous event onsets, W and REM; shown in `endogenous_event_definitions.ipynb` | `exo_endo_map/` |

### Units and cell types

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `cell_type_flow.py` | Narrow-spiking (peak-to-valley < 0.4 ms) and broad-spiking classes from the sortings, read by other scripts, and mean directed weights between the classes within and between cortex, hippocampus and thalamus; shown in `cell_types_flow.ipynb` | `cell_types/` |
| `interneuron_drive.py` | Mean directed weight from each source division onto every cortical narrow- and broad-spiking unit, per state and timescale | `interneuron_drive/` |
| `unit_qc.py` | Check: lab-standard sorting quality metrics and permissive, moderate and conservative pass flags for units on probes with the requested regions (`--regions`) | `unit_qc/` |

### Examples and figure data

| Script | What it computes | Output (`outputs/<folder>/`) |
|---|---|---|
| `pair_matrix_example.py` | Weights of every pair between one source probe and all other probes per state, for one example session; also used on the atlas cover; shown in `key_findings.ipynb` and `main_figs_designer.ipynb` | `pair_matrix_example/` |
| `raster_example.py` | W and REM rasters of two cortical populations with the co-activation signal, endogenous events, stimuli and triggered averages; shown in `key_findings.ipynb` | `raster_example/` |
| `raster_example_persistent.py` | The same stretches with persistent endogenous events and their detection signal (run after `raster_example.py`) | `raster_example_persistent/` |
| `leader_example.py` | One example population's held-out unit profiles and latencies around endogenous events, in two halves of the endogenous events; shown in `main_figs_designer.ipynb` | `leader_example/` |
| `persistent_examples.py` | The most and least persistent single endogenous events of one RSP population, W and REM; shown in `key_findings.ipynb` | `persistent_examples/` |
| `pwave_examples.py` | Single REM pontine P-waves followed or not by an endogenous event: pontine LFP, spikes and endogenous event times; shown in `key_findings.ipynb` | `pwave_examples/` |
| `stim_module_examples.py` | Module-sorted evoked and spontaneous wake weight matrices, both halves, per stimulus type, for three example sessions | `stim_module_examples/` |

## Notebooks

Notebooks read the script outputs; all but `brain_graph_atlas.ipynb` are committed with their stored outputs. Run `all_pairs_peek.ipynb` before the notebooks that read `outputs/all_pairs_summary/` (`brain_flow_figures`, `brain_modules_hierarchy`, `fast_scale_overview`, `key_findings`, and `main_figs_designer` through `key_findings`). The setup cells of `brain_flow_figures`, `brain_modules_hierarchy` and `fast_scale_overview` write `outputs/brain_maps/` (region centroids, sagittal projection), which other notebooks and `cortical_gradient.py` read. `key_findings` and `main_figs_designer` run setup cells of `nrem_rem_transitions` and `wake_theta_split`, and `main_figs_designer` also runs the setup cell and raster drawer of `key_findings`.

| Notebook | What it shows |
|---|---|
| `all_pairs_peek.ipynb` | The brain-wide all-pairs run: division and region order, reliability, example matrices, clock check, direction reversals |
| `arousal_trials.ipynb` | Weights on stimulus trials that wake the mouse from NREM vs matched NREM and wake trials |
| `brain_flow_figures.ipynb` | Brain-wide directed flow per state as a streamline map, edge bundling, hierarchy river, hive plots and lead-lag galaxy |
| `brain_graph_atlas.ipynb` | Atlas pages of each source region's connections on a 3D brain and a region ring, at 200 and 25 ms |
| `brain_modules_hierarchy.ipynb` | Region-by-region connectome and hierarchy scores per state and modality, Jia et al. modules by region, thalamic driver index |
| `brain_sequence.ipynb` | Brain-wide firing sequence from the weights: UP-onset and theta timing, brain maps, timescales, residual structure, cell classes, transmission |
| `ccg_shape_check.ipynb` | Peak-led vs trough-led atlas connections, the main comparisons with trough-led connections dropped or reversed, and the same split for population CCGs |
| `cell_types_flow.ipynb` | Directed order between narrow- and broad-spiking units within cortex and hippocampus and across them |
| `cohort_pair_ccg.ipynb` | Cortex-hippocampus pair CCGs across states: averages, direction, reliable spread, cross-state agreement, subfields |
| `cohort_population_ccg.ipynb` | Cortex-hippocampus population CCGs by state and jitter, per-animal weights, subfields and areas, duration-matched control |
| `cortex_areas.ipynb` | Order between cortical area populations by state, beside cortex-hippocampus pairs, stimulus-free and on stimulus trials |
| `cortical_gradient.ipynb` | NREM UP-onset latency and wake response latency along the cortical AP axis |
| `endogenous_event_definitions.ipynb` | Endogenous event definitions, persistence, onset timing by region, subcortical activity before onset, exogenous vs endogenous, CP and SNr units |
| `fast_scale_overview.ipynb` | Fast (25 ms) connections: example CCGs, matrices, division and laminar order, region hierarchy, modules, evoked matrices |
| `graph_states.ipynb` | Graph measures per state: trophic hierarchy, cyclic motifs, hubs by division, front vs back cortex |
| `key_findings.ipynb` | Summary, one figure per analysis: modules, brain-wide order, reliability, timescales, pattern persistence, endogenous events, P-waves, leaders |
| `main_figs_designer.ipynb` | Drafts of the main figures: recordings, brain-wide flow across states, inside an endogenous event, where across cortex, activity before endogenous events, and the brain as a graph of neurons |
| `nrem_rem_transitions.ipynb` | Cortex-to-hippocampus weights and theta gap by gap across REM entries and exits, and intermediate-state gap classes |
| `nrem_upstate_ccg.ipynb` | NREM UP-onset detector check, UP-aligned firing, cortex-to-hippocampus weights with and without the UP envelope |
| `overview_modules_ripples.ipynb` | Cortex-hippocampus survey: modules, directed pairs, ripples, cortical areas, DG-CA3 and monosynaptic checks, cross-probe coupling |
| `pilot_one_probe.ipynb` | Pilot on one probe with RSP above CA1 and DG: pair CCGs and weights by state, robustness, population version |
| `rem_theta_phase.ipynb` | Theta locking, theta-phase prediction of pair weights, wake-to-REM phase stability, theta-cycle order |
| `response_window_flow.ipynb` | Fast weights in the 0–200 ms response window vs 200 ms spontaneous stretches |
| `spont_vs_evoked.ipynb` | Division-level lead per mouse on stimulus trials minus spontaneous windows (`division_weights/`) |
| `stim_pair_ccg.ipynb` | Cortex-hippocampus pair CCGs on stimulus trials: before vs after onset, trial-matched controls, responsive units |
| `structure_pilot.ipynb` | Pilot of the plane decomposition of unit-by-unit weight matrices in three sessions |
| `subcortical_theta.ipynb` | Septal and anterior thalamic theta locking, REM theta phase relative to hippocampus, order with hippocampus and cortex |
| `wake_theta_split.ipynb` | Wake windows split by hippocampal theta/delta beside NREM and REM, and window-by-window theta correlations |

## Library and checks

`flowccg` is not installed: each script, and each check that imports it, puts the repo root on `sys.path` from its own file path, so imports work from any directory. The run lines and the checks' `upstream/modular_network/code` argument are relative to the repo root, so run them from there.

| Module | Contents |
|---|---|
| `flowccg/__init__.py` | Empty package marker |
| `flowccg/jitter_ccg.py` | Jia et al.'s jitter-corrected CCG and directed weight, vectorized over all pairs of two unit groups: `jitter_expectation`, `WEIGHT_WIN`, `directed_weight`, chunked and multi-window accumulators |
| `flowccg/cohort.py` | The standard cohort as a list of 204 probes (47 sessions, 28 mice), with `in_cohort()` |
| `flowccg/data.py` | Curated units, spike times (lab sorting loader), trial tables, stimulus-free same-state windows, 1 s pseudo-trials, binning, cortex and hippocampus groups |
| `flowccg/population.py` | Raw and PSTH-jitter CCG sums of two summed population trains per block (`block_ccgs`), and the normalized corrected CCG over chosen blocks (`corrected`) |
| `flowccg/modules.py` | Port of Jia et al.'s module clustering (`jia_clusters`; `fast=True` stops k-means at convergence) |
| `flowccg/ripples.py` | Sharp-wave ripple detection from the CA1 LFP: channel choice, envelope z-score, detection rules, CA1 population-burst validation |
| `flowccg/theta.py` | Hippocampal theta reference from the scoring LFP, spike phases, PPC1 with a shift null, spike-spike theta coherence and phase-slope index |
| `flowccg/upstates.py` | Cortical OFF periods and UP onsets from a pooled spike train, UP-aligned trial starts, binning of overlapping trials |

| Check | What it tests | Run |
|---|---|---|
| `checks/test_jitter_ccg.py` | `flowccg.jitter_ccg` against the upstream jitter and CCG code (with its one-line fix) on synthetic spikes: jitter expectation, corrected CCG, sign of a planted lead, accumulator equivalence | `python -I checks/test_jitter_ccg.py upstream/modular_network/code` |
| `checks/upstream_ccg_selftest.py` | The published upstream `get_ccgjitter` on synthetic spikes, then a patched copy; prints the peak lag and weight sign | `python -I checks/upstream_ccg_selftest.py upstream/modular_network/code` |
| `checks/population_bruteforce_check.py` | One probe's cortex-hippocampus population CCG from spike-time differences and Monte Carlo PSTH-jitter, against the stored FFT results (needs `outputs/cohort/` and `outputs/cache/`) | `python checks/population_bruteforce_check.py <subject>_<experiment>_<probe> --K 100` |

## Upstream reference code

`upstream/modular_network/` is a git submodule of https://github.com/jiaxx/modular_network, pinned at `c129d5e` (2023-06-08, `v1.0-2-gc129d5e`), licensed GPL-3.0. It is kept for reference and never edited; `flowccg/jitter_ccg.py` and `flowccg/modules.py` reimplement its estimator and its clustering (`functional_clustering.py`, `pca_basic.py` at 80 % variance). Its README cites the 2020 preprint; the published paper is Jia et al. 2022. Notes for running it (paths relative to `upstream/modular_network/`):

- `code/ccg.py` `get_ccgjitter` raises a ValueError as published, because the raw CCG keeps every trial and lag while the jitter term is cut to `target` and trial-averaged. One-line fix before the subtraction: `tempccg = np.nanmean(tempccg[:, :, target], axis=1)` (the patch `checks/upstream_ccg_selftest.py` runs).
- Input: spikes as neuron × condition × trial × time, with at least two conditions and two trials, and rates in Hz; only pairs with both rates > 2 Hz are computed. The output is complex (take the real part), pairs × lags × conditions. `xcorrfft(a, b)` puts "a leads b" at a negative lag, the opposite of `flowccg`; `checks/test_jitter_ccg.py` maps upstream lag k to −k.
- `code/jitter_python.py`: the branch for more than three dimensions runs only under Python 2 and the single-condition branch fails, so pass at least two conditions. The trial length must be a multiple of the jitter window.
- `ccg.py` imports `jitter_python` by bare name: put the `code/` folder on `sys.path` (the checks take `upstream/modular_network/code` as their argument), and use `python -B` to keep `__pycache__` out of the submodule.
- The notebooks (Python 3.6 kernels) read `~/data/...` and absolute paths; point them at the submodule's `data/` folder. `Fig1_clustering_method.ipynb` imports `umap`, and `Fig1_CCG.ipynb` calls a plotting module (`pu`) that is not in the upstream repository.
