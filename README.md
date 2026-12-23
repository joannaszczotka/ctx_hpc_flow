# ctx_hpc_flow

Question: does the direction of cortex ↔ hippocampus signal flow invert in NREM sleep relative to wake (REM as
the second contrast), measured with the directed jitter-corrected CCG weights of Jia et al. 2022
(Neuron 110:1585, doi:10.1016/j.neuron.2022.01.027).

## Layout

- `upstream/modular_network/`: git submodule of https://github.com/jiaxx/modular_network,
  pinned at commit c129d5e (2023-06-08), GPL-3.0. Reference only; do not edit. Our own
  code goes next to it, not inside it. Clone with `git clone --recurse-submodules`, or
  run `git submodule update --init` after a plain clone.
- `flowccg/jitter_ccg.py`: the estimator, Python 3, vectorised over all pairs of two unit
  groups. Positive lag / positive weight = the first group leads.
- `flowccg/data.py`: units (from the per-probe PSTH parquets), spike times (DisconFlow sorting
  loader), stimulus-free state windows between consecutive same-state stimuli, 1 s pseudo-trials.
- `scripts/pilot_one_probe.py`: all cortex x hippocampus pair CCGs for one probe, per state;
  writes `outputs/pilot/` (git-ignored). Run line, with the memory settings, in its docstring.
- `notebooks/pilot_one_probe.ipynb`: pilot figures and result (stored outputs).
- `flowccg/population.py`: summed-population CCGs kept per between-stimulus window.
- `scripts/cohort_population_ccg.py`: population CCGs for every standard-cohort probe with >= 5
  cortical and >= 5 hippocampal units (78 probes, 22 animals), jitter 25/50/100/200 ms; writes
  `outputs/cohort/` (git-ignored; ~0.5 GB, plus ~1.8 GB spike cache in `outputs/cache/`).
  Runs at low priority, 4 workers, a fresh process per probe; ~22 min.
- `notebooks/cohort_population_ccg.ipynb`: animal-level results, duration-matched control, summary.
- `scripts/cohort_pair_ccg.py`: every cortex x hippocampus neuron pair on the same 78 probes
  (146,501 pairs), jitter 25 and 200 ms, full-data CCGs (+-100 ms) and odd/even-half weights;
  writes `outputs/pairs/` (git-ignored, ~0.6 GB). Low priority, 4 workers; ~46 min.
- `notebooks/cohort_pair_ccg.ipynb`: pair-level results, reliable pair-to-pair spread, cross-state
  pair correspondence, hippocampal subfields, summary.
- `flowccg/upstates.py`: OFF periods / UP onsets from a pooled cortical train; UP-aligned trials.
- `scripts/nrem_upstate_ccg.py`: NREM UP-state test on the 58 probes with >= 20 cortical units:
  UP onsets from one half of the cortical units, timing and CCGs from the held-out half; writes
  `outputs/upstates/` (git-ignored). ~4 min.
- `notebooks/nrem_upstate_ccg.ipynb`: detector check, UP-onset-triggered rates, directed weights with
  the UP-onset envelope kept vs removed, summary.
- `flowccg/theta.py`: hippocampal theta reference (the session's scoring `HC` channel), spike phases,
  PPC1 across windows, time-shift null, spike-spike theta coherence and phase-slope index.
- `scripts/rem_theta_phase.py`: theta locking of every cortical and hippocampal unit, per state, on
  the cohort probes; writes `outputs/theta/` (git-ignored). ~16 min.
- `notebooks/rem_theta_phase.ipynb`: theta reference check, cortical locking by state and area,
  CCG rhythmicity, coherence, cortex-vs-hippocampus theta phase, summary.
- `scripts/cohort_stim_pair_ccg.py`: every cortex x hippocampus pair on STIMULUS TRIALS, Jia et al.'s
  design (onset-aligned trials, PSTH-jitter and normalisation per condition = stimulus type x state,
  equal-weight mean over conditions); post (0-1 s) and pre (-1-0 s) windows; trial-count-matched
  wake/NREM; writes `outputs/stim_pairs/` (git-ignored). ~25 min.
- `notebooks/stim_pair_ccg.ipynb`: stimulus-trial CCGs, directed weights pre vs post per state,
  trial-matched comparison, pair-to-pair structure, summary.
- `flowccg/ripples.py`, `scripts/nrem_ripple_ccg.py`: sharp-wave ripple detection from the CA1
  pyramidal-layer LFP (LF zarr; channel chosen across all CA1 probes by NREM ripple-band contrast),
  ripple-triggered firing, population and pair CCGs inside vs outside ripples; writes `outputs/ripples/`
  (git-ignored). `--revalidate` re-uses the saved candidates and applies the two-tier event rule (all
  candidates when the detector is NREM-specific, CA1-burst-validated candidates otherwise) and the session
  quality criteria; tables `sessions_reval.csv`, `manifest_reval.csv`.
- `scripts/unit_responsiveness.py`: stimulus responsiveness of every unit (Jia-style unit selection);
  writes `outputs/responsive/units.csv`.
- `scripts/dg_ca3_ccg.py`: DG x CA3 correlograms on every probe with both (direction check on a known
  pathway); writes `outputs/direction/`.
- `scripts/cross_probe_rsp.py`: cortex x hippocampus pairs across simultaneously recorded probes (RSP by
  default, `--areas nonRSP` for the other areas), stimulus-free trials, 25 / 200 ms weights with odd / even
  halves, plus a per-probe-pair clock check; writes `outputs/xprobe/`. Section 7 of the overview notebook.
- `scripts/nrem_rem_transitions.py`: cortex x hippocampus population CCGs per stimulus-free gap around NREM -> REM
  entries and REM exits (per-stimulus state labels, intermediate IS/T allowed), with HC theta / delta per gap;
  writes `outputs/transitions/`. `notebooks/nrem_rem_transitions.ipynb`: time courses, binned tests, exits,
  order vs theta gap by gap.
- `scripts/is_gaps.py`: cortex x hippocampus population CCG sums and HC theta / delta per stimulus-free gap,
  classified by bounding states (N-N, N-IS, IS-IS, IS-R, R-R); writes `outputs/is_gaps/`. Intermediate-state section
  at the end of `notebooks/nrem_rem_transitions.ipynb`.
- `scripts/window_theta.py`: HC theta / delta in every stimulus-free state window of the cohort runs (aligned with the
  per-window CCG sums); writes `outputs/wake_theta/windows.csv`. `notebooks/wake_theta_split.ipynb`: cortex ->
  hippocampus order by theta third within wake (and NREM, REM).
- `scripts/cortex_area_pops.py`: cortex x cortex. Per session with >= 2 probes, every cortical area on every probe
  with >= 5 units is one population; all population pairs (across and within probes), Jia's estimator on the
  stimulus-free windows of each state, 25 / 200 ms jitter, per-window sums; writes `outputs/cortex_areas/`.
  `notebooks/cortex_areas.ipynb`: size, reliability (data-matched to REM) and cross-state agreement of the
  order between areas, area x area matrices, anterior-posterior gradient (Allen area centres from
  `scripts/allen_area_centres.py`), VISp vs higher visual areas, cross-probe clock check.
  `--hpc` adds hippocampal populations (one per regional label on a probe with >= 5 units, plus all hippocampal
  units of the probe pooled) and computes the pairs involving hippocampus; writes `outputs/area_pops_hpc/`.
- `scripts/area_pops_stim.py`: the same cortex and hippocampal populations on stimulus trials (1 s after onset;
  condition = stimulus type x state, >= 10 trials; PSTH-jitter per condition; click / puff 195-220 ms masked).
  Stores each trial's exact contribution to the directed weight, so any trial subset combines exactly; writes
  `outputs/area_pops_stim/`. Sections 2 (cortex x cortex vs cortex x hippocampus, measured identically) and
  3 (stimulus-evoked) of `notebooks/cortex_areas.ipynb`.
- `scripts/all_pairs.py`: every single-unit pair within each session, brain-wide (all probes and regions; units with
  curated quality "good"; never across sessions). Per stimulus-free window and per block of 4 stimulus trials, each
  pair's exact contribution to the fast (25 ms) and slow (200 ms) directed weights, computed in the frequency domain
  as one matrix product per block; stimulus trials as in `area_pops_stim.py`. Writes one file per session to
  `outputs/all_pairs/` (a link to the shared data volume; about 35 GB in total).
  Stimulus conditions need >= 5 trials per stimulus type x state (modalities never pooled).
  `notebooks/all_pairs_peek.ipynb`: running look at the finished sessions (division x division order per modality and
  state, cortex -> hippocampus, reliability, Jia-style unit x unit and region x region matrices, state reversals, clock
  checks); per-session summaries cached in `outputs/all_pairs_summary/`.
- `scripts/brain_modules.py`: Jia et al.'s module clustering (driver / weak / driven) on each session's brain-wide
  single-unit matrix, per state and timescale, with shuffled-matrix controls; writes `outputs/brain_modules/`.
  `flowccg.modules.jia_clusters(..., fast=True)` stops k-means at convergence (identical labels to the fixed
  1000-iteration port, about 50x faster).
  `notebooks/brain_modules_hierarchy.ipynb`: brain-wide region x region directed connectome per state (per-animal
  region-pair weights, sign consistency across animals), directed order on a sagittal Allen projection, hierarchy
  score per region and state (least-squares potentials, HodgeRank) with animal resampling, driver / driven units by
  region, module stability across states, hierarchy by stimulus modality and the thalamic driver index.
- `scripts/thal_driver.py`: per thalamic single unit, its mean directed weight onto cortical units (all cortex, SSp,
  visual cortex) per condition (stimulus-free; click / flash / puff) x state and timescale, with nucleus classes
  (first-order relay, higher-order, intralaminar/midline, motor, anterior); writes `outputs/thal_driver/`.
- `notebooks/brain_flow_figures.ipynb`: directed flow on the brain as a streamline field over the interpolated hierarchy
  score (sagittal Allen projection), hierarchical edge bundling of reproducible single-unit directed pairs in one
  session (split-half criterion with an opposite-sign noise control), the hierarchy river across states, hive plots per
  state and a map of every unit coloured by its driver index.
- `scripts/fast_edges.py`: reproducible fast (25 ms jitter) single-unit connections per session and condition
  (strongest 1 % in both odd and even stretches, same sign; opposite-sign noise control; counts also matched to REM
  data); writes `outputs/fast_edges/`. `notebooks/fast_scale_overview.ipynb`: Jia et al.-style fast-timescale figures
  (example CCGs across states, session connection matrix, division connection density and direction, cortical laminar
  order, fast regional order incl. flash, connection density by state, driver / driven module distribution by
  division, area and layer with divergence and convergence degrees, and the same across states).
- `scripts/subcortical_theta.py`: septal (lateral septum, SF, TRS) and anterior-thalamic units against hippocampus and
  cortex: theta locking and preferred phase per state, and population directed order (25 / 200 ms jitter); writes
  `outputs/subcortical/`. `notebooks/subcortical_theta.ipynb`.
- `scripts/mono_pairs.py`: putative monosynaptic pairs (sharp 1-4 ms peaks, nearby same-region units),
  leader/follower cell types from waveform width, and agreement of the directed weight's sign with the
  leader; writes `outputs/direction/mono_pairs.csv`, `mono_units.csv`.
- `scripts/cohort_module_ccg.py`: full directed connectivity matrices (all cortical and hippocampal
  units per probe, stimulus trials, Jia's estimator); `flowccg/modules.py` + `scripts/jia_modules_cluster.py`:
  the paper's module clustering (PCA 80 %, consensus k-means k = 3, Ward) with a shuffled-matrix control;
  writes `outputs/modules/` (git-ignored).
- `notebooks/overview_modules_ripples.ipynb`: per-animal connectivity matrices and modules, reliably
  directed pairs, ripples, and the overall findings across the repo.
- Compute jobs run under descriptive process names via interpreter symlinks in `outputs/bin/`
  (`ctxflow_ripples`, `ctxflow_modules`).
- `checks/test_jitter_ccg.py`: our estimator against the upstream code on synthetic spikes.
  Run: `python -I checks/test_jitter_ccg.py upstream/modular_network/code`
- `checks/upstream_ccg_selftest.py`: synthetic-spike test of the upstream CCG code as published.
  Run: `python -I checks/upstream_ccg_selftest.py upstream/modular_network/code`

## The method (STAR Methods, "Cross-correlogram")

- 1 ms bins; CCG via FFT, normalised by the geometric-mean rate and by the triangular
  overlap count (theta).
- Jitter correction: the analytical PSTH-jitter expectation (Harrison & Geman 2009; port
  of Smith's jitter.m), 25 ms window. This removes stimulus-locked structure and anything
  slower than 25 ms. It needs a trials × time array (they used drifting-grating trials;
  the `_spon` adjacency matrices in `data/CM/` are their spontaneous version).
- Directed weight = sum of CCG over (0, 13] ms − sum over [−13, 0) ms.
- Pairs: units > 2 Hz. Modules: PCA (80 % variance) → consensus k-means (100 runs) →
  hierarchical clustering of the co-association matrix, k = 3.

## Upstream code: what does and does not run

- `code/ccg.py::get_ccgjitter` needs one change before it runs (otherwise ValueError,
  broadcast): trim and trial-average the raw CCG the same way as the jitter term,
  `tempccg = np.nanmean(tempccg[:, :, target], axis=1)`.
- Sign: `xcorrfft(a, b)` puts "a leads b" at NEGATIVE lag. Their notebooks apply
  `np.fliplr` before taking the weight. Lock the convention with the self-test before
  interpreting any direction.
- `code/jitter_python.py` is Python 2 in its >3-D branch (float in reshape). Time length
  must be a multiple of the jitter window, because the padding branch does not grow the
  array.
- The rest is clustering and plotting on their saved adjacency matrices (`data/CM/`).
- `scripts/cortical_gradient.py`: timing along the cortical anterior-posterior axis: NREM UP-onset latency per cortical area (UP onsets
  from one half of the cortical units, rate-normalised half-rise of the other half), wake stimulus response latency per area and stimulus
  type, and (`--window`) 0-200 ms directed weights between cortical areas oriented anterior -> posterior; writes `outputs/cortical_gradient/`.
  `notebooks/cortical_gradient.ipynb`.
- `scripts/event_flow.py`: whether a spontaneous cortical ensemble event travels across cortex, and in which direction. The
  events are those of `scripts/event_drivers.py`; every other cortical area of at least five units is timed around them and
  its half-rise read off its own population profile. Latency rather than weight is the currency, because the pairwise
  weights of `scripts/all_pairs.py` shrink in REM across the board and their anterior -> posterior share is the same in
  every state once each state is divided by its own mean magnitude. Each area carries its Allen CCF anterior-posterior
  centre (`scripts/allen_area_centres.py`, the atlas and not any individual brain), so two slopes separate a front-to-back
  travelling event (half-rise against signed distance from the detector) from one spreading outward in either direction
  (against absolute distance); `spans` marks the detector cells that have cortex on both sides, the only ones for which
  the second slope means anything. Shuffled event times give the floor. Writes `outputs/event_flow/`.
- `scripts/laminar_onset.py`: which cortical layer group moves first, supragranular (1, 2/3) or infragranular (5, 6), compared
  inside one region x probe population so that only depth differs; layer 4 is left out. Spontaneous events are detected in
  two folds, one half of each group detecting and the other halves timed, with each group carrying half of the detection
  signal; stimuli (click, flash, puff, never pooled) are timed around onset over their early response. The groups are timed on
  equal numbers of units, by half-rise and by the shift that best aligns their profiles; event times shuffled and layer labels
  permuted give the nulls. Writes `outputs/laminar_onset/`.
- `scripts/laminar_ccg.py`: directed coupling between cortical layers. The Jia et al. weight of every pair of one supragranular
  (1, 2/3) and one infragranular (5, 6) unit inside the same region x probe population, stimulus-free, per state and at 25, 50
  and 200 ms jitter, rebuilt from the stored block sums of `scripts/all_pairs.py` (memory-mapped, only the needed pair columns
  read). Reported as the share of the population's coupling that runs deep -> superficial, normalised by the mean absolute
  weight of every pair in the population so that REM's global shrinkage and the layer labels both drop out; all units and
  broad-spiking pairs only; pairs within 100 um left out; fifty layer-label permutations per population as the null.
  Writes `outputs/laminar_ccg/`.
- `scripts/matrix_contrast.py`: block structure of evoked vs spontaneous single-unit matrices per session and stimulus type (share of the
  matrix's sum of squares in the module-block means); used to choose the example matrices; writes `outputs/matrix_contrast/`.
- `scripts/skew_structure.py`: cross-validated decomposition of the antisymmetric unit x unit weight matrix into planes (eigenvectors of
  iW), reproducible energy per plane on held-out folds, ranking component, unit angles and radii; writes `outputs/skew_structure/`.
  `notebooks/structure_pilot.ipynb` (three sessions).
- `scripts/reliability_distance.py`: split-half reliability of directed weights against the distance between the two units (same probe:
  depth separation; different probes), per state and timescale; writes `outputs/reliability_distance/`.
- `scripts/reliability_responders.py`: the same for pairs of stimulus-responsive vs non-responsive neurons (wake responders per stimulus
  type, Disconnection responder table), evoked vs matched spontaneous trials; writes `outputs/reliability_responders/`.
- `scripts/responder_states.py`: wake-defined responders followed across states in stimulus-free activity (same units in every state,
  data matched to REM): reliability by distance and pair class, cross-validated structure of the responder subnetwork against
  size-matched and firing-rate-matched non-responder subnetworks, plane overlap between states; writes `outputs/responder_states/`.
- `notebooks/key_findings.ipynb`: one figure per finding: Jia et al.'s modules reproduced (matrices, module distribution, divergence and
  convergence, evoked vs spontaneous on held-out trials), no direction inversion between states, the slow thalamus -> cortex ->
  hippocampus order across states, reliability against distance, and the wake-responder subnetwork across states.
- `scripts/all_pairs.py` with `CTXFLOW_ALLPAIRS_LS=50`: the same terms for other jitter windows, written to `outputs/all_pairs_j50/`.
- `scripts/region_pairs.py`: region-pair and major-division-pair weights per session, state and timescale (25, 50, 200 ms jitter), all
  computed the same way from the stored terms; writes `outputs/region_pairs/`. Section 6 of `notebooks/key_findings.ipynb` compares the
  three timescales (reliability against distance, inversion screen, division order across states, responder-subnetwork ranking).
  `scripts/reliability_distance.py` and `scripts/responder_states.py` include the 50 ms terms when `outputs/all_pairs_j50/` exists.
- `scripts/sequence_raster.py`: per-unit lead/lag rank from the slow and intermediate weights (percentile within session, half A of the
  stimulus-free windows) and REM plane angle; the same units' firing on half B around NREM UP onsets and across the REM theta cycle, and wake
  click / flash / puff responses; writes `outputs/sequence_raster/`. `notebooks/brain_sequence.ipynb`: the brain-wide firing sequence
  (rasters sorted by the weight-derived order, held-out validation, sequence atlas, weather map of directed order across states and timescales,
  residual structure, event-by-event stereotypy and firing-rate checks).
- `scripts/residual_structure.py`: share of the reproducible pair-weight structure explained by single-neuron timing (UP-locked profiles, theta
  tuning) and by the strongest planes of an independent fold; residuals by pair class and by region pair; writes `outputs/residual_structure/`.
- `scripts/sequence_stereotypy.py`: the weight-derived order in individual NREM UP onsets and REM theta cycles (held-out data), with firing-rate
  control, shuffles and a stereotyped benchmark; writes `outputs/sequence_stereotypy/`.
- `scripts/sequence_matrix.py`: every pair weight (half B) binned by the two units' positions (half A: NREM rank, wake rank, REM theta position),
  per state and timescale, with 1-D profiles over the position difference; writes `outputs/sequence_matrix/`. Figure 8 of
  `notebooks/brain_sequence.ipynb`.
- `scripts/thalamus_upstate.py`: NREM UP onsets detected from cortex, thalamus, hippocampus or midbrain (rate-scaled silence threshold); unit
  half-rise latencies per definition, per-event rise of the pooled thalamic vs cortical populations, thalamic nucleus classes at UP onsets and
  ends (firing and bursts before DOWN onset); writes `outputs/thalamus_upstate/`. Figure 9 of `notebooks/brain_sequence.ipynb`.
- `scripts/line_loop.py`: shares of the reproducible directed-weight structure explained by the NREM ranking (line) and the REM theta loop, scored
  on the same footing with state-matched amounts of data, for all pairs and for distant broad-spiking pairs; writes `outputs/line_loop/`.
  Figure 10 of `notebooks/brain_sequence.ipynb`.
- `scripts/rem_episodes.py`: directed weights per stimulus-free gap, grouped into REM and NREM episodes; gap-to-gap agreement of neurons' mean
  weights and of pair weights within and between episodes; writes `outputs/rem_episodes/`. Figure 10 of `notebooks/brain_sequence.ipynb`.
- `scripts/transmission_states.py`: putative monosynaptic excitatory and inhibitory links between nearby neurons (sharp 1–4 ms correlogram peak
  or trough against a partially hollow Gaussian baseline), with spike transmission, relative impact and background per state and per-state
  detection p-values; writes `outputs/transmission_states/`. Figure 11 of `notebooks/brain_sequence.ipynb`.
- `scripts/synchrony_states.py`: fast (±1–3 ms, against the same baseline) and broader (±10 ms vs 25–50 ms flanks) synchrony of every pair on
  the same probe 25–1000 µm apart, per state, with waveform class and region; writes `outputs/synchrony_states/`.
- `scripts/interneuron_drive.py`: for every cortical neuron, the mean directed weight from each source population (division; cortex split
  into same and other probes), per state and timescale (25, 50, 200 ms), with the target's waveform class; writes `outputs/interneuron_drive/`.
- `scripts/transmission_controls.py`: the links of `scripts/transmission_states.py` recomputed under matched conditions - NREM UP
  states only, wake split into quiet and active by hippocampal theta/delta, and presynaptic spikes binned by the interval since the
  previous one - each condition cut into epochs that are concatenated with an offset so that no spike-time difference crosses an
  epoch; writes `outputs/transmission_controls/`. `state_epochs()` is the shared definition of the six conditions and is imported by
  the pattern scripts below.
- `scripts/pattern_recurrence.py`: how long a population pattern holds and whether it comes back, per condition. Spikes are binned
  (25 and 100 ms), z-scored within the condition and optionally demeaned over neurons; reports the cosine against lag inside an
  epoch, the distribution of cosines between bins at least a second apart, and the same between two different conditions, each with
  a circular-shift control; writes `outputs/pattern_recurrence/`.
- `scripts/evoked_template_match.py`: whether spontaneous activity re-expresses the wake evoked ensemble pattern. The template is
  the population vector at a given latency after a stimulus in wake, matched to spontaneous bins in each condition, with a
  split-half reliability ceiling and a circular-shift floor; writes `outputs/evoked_template_match/`.
- `scripts/pattern_dwell.py`: the hold curve, pattern-state segmentation, the autocorrelation and theta phase of the state
  boundaries, and the same measures applied to single wake evoked trials from the response peak, so that a spontaneous pattern and
  an evoked response are read on one scale; writes `outputs/pattern_dwell/`. `CTXFLOW_DWELL_BIN` sets the bin in ms and
  `CTXFLOW_DWELL_POP` restricts the population to one division (e.g. `Isocortex`, written to `outputs/pattern_dwell_isocortex/`).
  Section 8 of `notebooks/key_findings.ipynb`.
- `scripts/connectome_flow.py`: the directed weight matrix read as a flow field - split by the Hodge decomposition into a gradient
  (a strict order) and its cyclic remainder, the rotation rates of the leading planes of that remainder against the session's theta
  peak, and the matrix used as a dynamical operator whose prediction of the next population step is scored against label-shuffled
  and other-state controls, all cross-validated between halves of the windows; writes `outputs/connectome_flow/`.
- `scripts/pattern_peaks.py`: spontaneous population-rate peaks as anchors. Per condition it finds the local maxima of the mean
  z-scored deviation over units (25 ms bins, at least 300 ms apart, scaled by each unit's wake standard deviation), keeps the
  strongest with the count matched across conditions, and reports the cosine between the pattern at a peak and the pattern Delta
  later, against the same peaks read on circularly shifted units; also the hold curve for the gain an anchor buys, peak-height
  bands, and statistics of whether a peak is a discrete event at all (spread, skew and kurtosis of the population signal, height
  in its own standard deviations, rate of passing three of them against a Gaussian, the uniform share of the deviation, the
  participation ratio, and how much peaks resemble each other). Writes `outputs/pattern_peaks/`; `CTXFLOW_PEAKS_POP` restricts the
  population to one division, `CTXFLOW_PEAKS_BIN` sets the bin.
- `scripts/peak_drivers.py`: what precedes a spontaneous cortical population peak. Peaks are detected from a random half of the
  cortical units and the peri-peak profile is measured on the other half and on every subcortical division, each unit normalised
  to its own pre-peak baseline, so that no population is timed at events it helped choose; reports each division's mean profile,
  its half-rise and peak time, and the per-unit half-rise with region. Writes `outputs/peak_drivers/`.
- `scripts/spont_cosine.py`: the Disconnection `build_cosine` method applied to stimulus-free activity. Within each state and each
  region x probe cell of cortical units it finds peak ensembles - local maxima of the fraction of units above their own baseline,
  or of the mean deviation over units, each required to exceed the 99.9th percentile of the same quantity when every unit is
  circularly shifted - takes the population vector there as the template, and reports the cosine against that state's own activity
  as a function of lag, with `shuffle_units` and circular-shift nulls, three baselines and event counts matched across states.
  Normalisation follows `build_cosine`: no z-scoring and no removal of the mean over units. Writes `outputs/spont_cosine/`.
- `scripts/dropout_qc.py`: population silences that are one probe's own. Per session, state and probe it counts the 100 ms
  windows in which that probe's whole population is silent and how often the other probes are silent at the same moment; a
  silence seen on one probe while the rest of the brain fires is local, and the script reports it without deciding whether it is
  a recording dropout or local tissue silence. Writes `outputs/dropout_qc/`.
- `scripts/stim_vs_spont_events.py`: the stimulus-driven counterpart of `scripts/spont_cosine.py`, on the same cells and the same
  co-activation signal: the peri-stimulus profile per modality and state (never pooled), its peak and peak time, and the bar a
  spontaneous event has to clear in that state. Writes `outputs/stim_vs_spont_events/`. Section 9 of `notebooks/key_findings.ipynb`.
- `scripts/raster_example.py`: display data for the Figure 11 raster - one named region x probe group of cortical units on a probe
  `dropout_qc` never flags, a continuous stretch of wake and of REM spanning several stimulus-free windows so the stimuli are
  inside them, with the events of `spont_cosine` and the population-silence counts that show the example carries no dropouts.
  Writes `outputs/raster_example/`.
- `scripts/detect_endogenous_events.py`: the endogenous (spontaneous) cortical ensemble events, detected once per recording
  for every analysis that uses them. The rule is the one drawn in Figures 10 and 11: in one region x probe population of
  cortical units, the co-activation (mean deviation of the units from their own mean rate, over the population's mean
  rate; 10 ms bins, 20 ms smoothing) passing the 99.9th percentile of the same quantity with every unit circularly
  shifted, local maxima at least 300 ms apart, stimulus-free windows of W, NREM UP and REM, the whole state. Each
  population is split into halves in two folds, one half detecting and the other held out, and each event carries the
  persistence of the held-out pattern (cosine at -50 to +200 ms, beside the shifted-unit floor) together with matched
  control moments. Writes `outputs/endogenous_events/`.
- `scripts/endogenous_ccg.py`: who leads an endogenous event, by Jia et al.'s jitter-corrected CCG on trials aligned to the
  events of `scripts/detect_endogenous_events.py` rather than to stimuli. Targets are the held-out half of the event's
  population, drivers every unit outside it; [-200, +200) ms trials, events thinned so trials do not overlap; PSTH-jitter
  per state at 25, 50, 100 and 200 ms; the same on the matched control moments, so the event-specific part (event minus
  control) is separated from the ordinary spontaneous lead-lag. Wake and REM, wake capped at 500 trials per
  population-fold with a REM-sized subset for state comparisons. One task per population and fold. Writes
  `outputs/endogenous_ccg/`.
- `scripts/endogenous_theta.py`: the hippocampal theta phase and amplitude at every endogenous event and matched control
  moment (scoring 'HC' channel, the session's REM theta peak +/- 2 Hz, every state). Writes `outputs/endogenous_theta/`.
- `scripts/bert_pwaves.py`: pontine P-waves in REM on ANPIX44-Bert imec2, the one probe squarely in the pons: CAR'd
  pontine-band mean, 5-30 Hz, troughs below -4 SD of REM, 100 ms apart; NREM judged against REM's bar for selectivity; each
  P-wave carries its theta phase. Writes `outputs/pwaves/`.
- `scripts/endogenous_laminar.py`: whether the superficial layers of a population move before its deep layers at an
  endogenous event, using only the held-out half of each population: the baseline-scaled firing of held-out supragranular
  and infragranular units from -500 to +200 ms around events and matched controls (W, NREM UP, REM), and the jitter-
  corrected CCG from supragranular to infragranular units on [-500, +500) ms event and control trials at 25-500 ms jitter,
  pairs within 100 um left out. Writes `outputs/endogenous_laminar/`.
- `scripts/endogenous_drift.py`: how fast a cortical population's held-out pattern drifts, per state, from 10 ms to 4 s,
  anchored at endogenous events, at random moments, and at non-event moments whose pattern is as strongly expressed as at
  the events (quantile-matched length of the demeaned z vector), each beside circularly shifted units. Writes
  `outputs/endogenous_drift/`.
- `scripts/endogenous_origin.py`: where endogenous events start. (A) Within a population, the latency of every held-out unit
  around the events (centre of mass of its rise above baseline), the split-half reliability of that order against control
  moments (and in wake at REM's event count), and per-unit latencies for comparing the order across states. (B) Between
  cortical populations of a session, the asymmetry of their event-time cross-correlation against jittered copies. Writes
  `outputs/endogenous_origin/`.
- `scripts/leader_cells.py`: one table of held-out units with their latency around their population's endogenous events
  (from `scripts/endogenous_origin.py`, relative to the population and state median), a leader flag (earliest third of each
  population and state), layer, waveform class and firing rate. Writes `outputs/leader_cells/`. Section 16 of
  `notebooks/key_findings.ipynb`.
- `scripts/exogenous_leaders.py`: whether the cells that lead endogenous events also lead stimulus responses: for the same
  held-out units, the latency of each unit's response to click, flash and puff (centre of mass of its firing above baseline
  in the first 150 ms, the measure of `scripts/endogenous_origin.py`), wake and REM trials, with the split-half reliability
  of the evoked order. Writes `outputs/exogenous_leaders/`.
- `scripts/endogenous_rate_matched.py`: endogenous event rates at an equal number of units: every cortical population of
  `scripts/detect_endogenous_events.py` re-detected from 10 of its units drawn at random ten times, same rule, whole state,
  so that rates can be compared across areas and states directly. Writes `outputs/endogenous_rate_matched/`.
- `scripts/rem_driver_screen.py`: unit-level screen for drivers of endogenous events. Every unit outside an event's population,
  anywhere in the brain, tested on its own: its rate in the 150 ms before each event (and after it) minus its baseline, at
  events against matched control moments (Mann-Whitney, signed z), with a lead index (rise before minus rise after, events
  minus controls); W and R. Writes `outputs/rem_driver_screen/`.
- `scripts/event_drivers.py`: what precedes a spontaneous cortical ensemble event. Events come from a random half of a region x
  probe cell's cortical units, by the rule of `scripts/spont_cosine.py`, and every other population - the rest of that cell, the
  rest of cortex and each subcortical division - is timed around them, so nothing is timed at events it helped select. Each
  profile is jitter corrected by rebuilding it with the event times displaced within 200 ms, which removes the slow co-variation
  of firing rates; reported per division and per unit (with region, so thalamic nucleus class or any other grouping can be
  applied afterwards) as the profile, its half-rise and peak, and the mean over fixed windows before, at and after the event.
  Writes `outputs/event_drivers/`. Section 10 of `notebooks/key_findings.ipynb`. The detector cell holds `2 * MIN_CELL_U`
  units so that each half keeps `MIN_CELL_U`; `CTXFLOW_EVDRV_CELLU` and `CTXFLOW_EVDRV_OUT` rebuild the cohort at another
  half-size, into its own directory, for sessions whose cortex is spread over several areas and for testing how much the
  cohort depends on that size.
- `scripts/event_predict.py`: whether a single spontaneous cortical event can be told from a matched random moment by what came
  before it, which the triggered averages of `scripts/event_drivers.py` cannot answer. Each control sits one to three seconds
  either side of its own event, in the same epoch and clear of every other event, so both share the slow state and only the
  moment differs; drawn anywhere in the recording instead, controls fall in quiet stretches and every population scores an AUC
  near 0.9 for that reason alone. Reported per division and per thalamic unit as the area under the ROC curve, the same on a
  fixed number of units so divisions are comparable, and the fraction of events caught at 5 and 10 per cent false alarms.
  Writes `outputs/event_predict/`.
- `scripts/pair_matrix_example.py`: the directed weights of one session written unreduced, as the units of one source probe
  against the units of every other probe, one matrix per state, rebuilt from the stored sums exactly as `connectome_flow.py`
  does it and ordered by probe, region and depth. Writes `outputs/pair_matrix_example/`. Section 11 of
  `notebooks/key_findings.ipynb`.
- `scripts/update_measure_validation.py`: which measures of pattern stability can detect discrete updating at all. Builds
  synthetic populations whose ground truth is set by hand - a pattern held for a fixed time then replaced, a continuous
  rotation matched to it at that lag, and no pattern at all - with the same unit counts, rates, binning and per-unit drift as
  the recordings, and runs every candidate on all three. A measure passes only if it separates discrete from drift and returns
  nothing on the third. Writes `outputs/update_measure_validation/`.
- `scripts/stim_drivers.py`: what carries a stimulus into cortex, timed the same way `event_drivers.py` times what precedes
  an internal event, so the two can be put side by side. Per state and modality, never pooled, every division's peri-stimulus
  profile, half-rise, peak and window means, with trials matched in number across states. No jitter correction and none
  needed: the stimulus is timed outside the brain. Writes `outputs/stim_drivers/`.

