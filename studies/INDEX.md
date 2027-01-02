# Study index

Start with the [progress paper](../paper/progress.pdf) or [reproduction guide](../REPRODUCING.md). The entries below keep the original studies and their supporting notes together. Some studies have several notes. The reports use different data draws, losses and resource assumptions. Compare methods within each experiment.

Each **bundle** is a complete archived package for that study or check. **Code** opens a browsing copy of its sources. Standalone early studies have direct script links. The final lists include additional circuits, demonstrations and the invariant-distance tests.


## Physical quantum hardware

[Sections 9 and 10](../paper/progress.pdf#page=10) cover the first seven-qubit runs on IBM Fez. Both jobs used 64 shots per input on 25 inputs. The [study guide](../hardware/) distinguishes the 24 known-law scores from the archived check and explains the timing protocol.

| Result | Implementation | Records |
|---|---|---|
| [Adaptive quantum estimation of unknown reversible sources](../paper/adaptive_reversible.pdf) | [Analysis and replay](../src/adaptive_reversible/) · [LaTeX](../paper/adaptive_reversible.tex) | [24-source pilot](../src/adaptive_reversible/pilot/) · [48-source blinded replication](../src/adaptive_reversible/K48/) · [Per-source scores](../src/adaptive_reversible/K48/scores.json) |
| [Magnifying the misfit of a fitted density](misfit_magnifier.pdf) | [Implementation](../src/misfit_magnifier/) | [Four tests](misfit_magnifier_tests.pdf) · [Records](../src/misfit_magnifier/results/) |
| [IBM Fez experiment](../hardware/IBM_Fez_Droplet_results.pdf) | [Benchmark](../hardware/benchmark.py) · [Classical controls](../hardware/independent.py) | [Measurements](../hardware/actual/hardware.json) · [Retrieval](../hardware/actual/ibm_verification.json) · [Bundle](../hardware/IBM_Fez_Droplet_experiment.zip) |
| [The 1997 pairing sum on four qubits](pairing_sum.pdf) | [Circuits and fixed criteria](../src/pairing_sum/hardware.py) · [Commands](../src/pairing_sum/README.md) | [Counts](../src/pairing_sum/results/hardware.json) |
| [Offline pilot](../hardware/OFFLINE.md) | [IBM layout check](../hardware/check_ibm_layout.py) | [Aer results](../hardware/results/offline.json) · [CPU repeat](../hardware/results/cpu_recheck.json) |

## Data encoding and hardware feasibility

[Sections 6–8 of the report](../paper/progress.pdf) track the cost of loading individual rows, preparing a histogram state and sending selected features to a quantum circuit. The [encoding folder](../encoding/) includes a CSV example and [downloadable kit](../encoding/QM_npde_encoding.zip). The numerical comparisons use offline models.

| Result | Implementation | Records |
|---|---|---|
| Empirical state preparation | [Histogram compiler](../encoding/load_histogram.py) | [Amplitude checks](../encoding/loader_checks.txt) |
| Data to circuit and back | [CSV interface](../encoding/hybrid.py) | [Input checks](../encoding/input_path_checks.txt) |
| Host overhead | [Timing protocol](../encoding/input_audit.py) | [Times](../encoding/input_audit.txt) |
| Hardware mapping | [Qiskit transpilation](../encoding/compile_cost.py) | [Gate counts and depths](../encoding/compiled.csv) |
| Decoder sensitivity | [Aer simulation](../encoding/noise_check.py) | [Distances](../encoding/noise.txt) |

## Photonic designs, geometry and physical access

| Report or technical note | Materials |
|---|---|
| [From path sums to a photonic density estimator](photonic_density.pdf) | [Script](droplet_photon.py) · [TeX](photonic_density.tex) · [Check](check_photonic.py) |
| [The 1997 pairing sum as a density estimator and as a circuit](pairing_sum.pdf) | [Code and results](../src/pairing_sum/) · [TeX](pairing_sum.tex) |
| [Squared complex kernels near a Gaussian](squared_kernel_theorem.pdf) | [Checks and simulation](../src/squared_kernel_theorem/) · [Lean proof](../src/squared_kernel_theorem/lean/) · [TeX](squared_kernel_theorem.tex) |
| [Squared complex kernels near a mixture](squared_kernel_mixtures.pdf) | [Checks and simulation](../src/squared_kernel_mixtures/) · [TeX](squared_kernel_mixtures.tex) |
| [Correcting a fitted family](corrected_fit.pdf) | [Checks and simulation](../src/corrected_fit/) · [Lean proof](../src/corrected_fit/lean/) · [TeX](corrected_fit.tex) |
| [Magnifying the misfit of a fitted density](misfit_magnifier.pdf) | [Code, hardware counts and results](../src/misfit_magnifier/) · [TeX](misfit_magnifier.tex) |
| [Complex amplitudes in a Droplet walk](complex_droplet.pdf) | [Script](complex_droplet.py) · [TeX](complex_droplet.tex) |
| [Interacting Droplets and classical simulation](interacting_droplets.pdf) | [Script](interacting_droplets.py) · [TeX](interacting_droplets.tex) |
| [Collision-generated phase masks](droplet_collisions.pdf) | [Script](droplet_collisions.py) · [TeX](droplet_collisions.tex) |
| [Repeated interactions and noncommuting rotations](repeated_droplets.pdf) | [Script](repeated_droplets.py) · [TeX](repeated_droplets.tex) |
| [A blinded Ramsey mapping pilot](garching_pilot.pdf) | [Bundle](droplet_experiments.zip) · [Code](../src/droplet_experiments/) · [Multivariate example](multivariate_droplet.py) |
| [Multivariate kernels and conditional prediction](droplet_inference.pdf) | [Bundle](droplet_inference.zip) · [Code](../src/droplet_inference/) |
| [Local Hessian estimation and adaptive geometry](hessian_droplets.pdf) | [Bundle](hessian_droplets.zip) · [Code](../src/hessian_droplets/) |
| [Autonomous deformation of a Droplet](autonomous_droplets.pdf) | [Bundle](autonomous_droplets.zip) · [Code](../src/autonomous_droplets/) |
| [Coherent shape adaptation and query cost](coherent_droplets.pdf) | [Bundle](coherent_droplets.zip) · [Code](../src/coherent_droplets/) |
| [Local implementation of spectral interactions](local_droplets.pdf) | [Bundle](local_droplets.zip) · [Code](../src/local_droplets/) |
| [A distributed query with a communication budget](entangled_inference.pdf) | [Bundle](entangled_inference.zip) · [Code](../src/entangled_inference/) |
| [Unrestricted communication and reversible row queries](general_entangled.pdf) | [Bundle](general_entangled.zip) · [Code](../src/general_entangled/) |
| [Coherent access and physical memory costs](droplet_memory.pdf) | [Bundle](droplet_memory.zip) · [Code](../src/droplet_memory/) |
| [Direct sensing of a fluctuating field](direct_observation.pdf) | [Bundle](direct_observation.zip) · [Code](../src/direct_observation/) |
| [Random projections and whole-density risk](projection_advantage.pdf) | [Bundle](projection_advantage.zip) · [Code](../src/projection_advantage/) |
| [Finite-sample optical sensing with calibration](oscillator_lab.pdf) | [Bundle](oscillator_lab.zip) · [Code](../src/oscillator_lab/) |
| [Comparison with independent squeezed probes](squeezed_benchmark.pdf) | [Bundle](squeezed_benchmark.zip) · [Code](../src/squeezed_benchmark/) |
| [Square-root learning and finite readout](root_comparison.pdf) | [Bundle](root_circuit.zip) · [Code](../src/root_circuit/) |

## Square roots, regularization and learning

| Report or technical note | Materials |
|---|---|
| [Learning with interacting real rotations](root_derivation.md) | [Bundle](root_circuit.zip) · [Code](../src/root_circuit/) |
| [A coherent Hellinger gain for interacting Droplets](gain_derivation.md) | [Bundle](coherent_gain.zip) · [Code](../src/coherent_gain/) |
| [Collective Droplet learning with exact scores](collective_derivation.md) | [Bundle](collective_droplets.zip) · [Code](../src/collective_droplets/) |
| [Finite-time noncommuting Droplet learning](finite_time_derivation.md) | [Bundle](finite_time_droplets.zip) · [Code](../src/finite_time_droplets/) |
| [Adaptive density estimation through a many-body Droplet interaction](manybody_derivation.md) | [Bundle](manybody_droplets.zip) · [Code](../src/manybody_droplets/) |
| [A Droplet estimator with coherent memory](persistent_derivation.md) | [Bundle](persistent_droplets.zip) · [Code](../src/persistent_droplets/) |
| [Local Droplet couplings from the self-dual ignorance action](local_couplings_derivation.md) | [Bundle](local_couplings.zip) · [Code](../src/local_couplings/) |
| [Droplet circuits whose interaction depth grows with dimension](growing_derivation.md) | [Bundle](growing_droplets.zip) · [Code](../src/growing_droplets/) |
| [A queryable Droplet density learned from observations](queryable_droplet_derivation.md) | [Bundle](queryable_droplets.zip) · [Code](../src/queryable_droplets/) |
| [Persistent entangled memory for multivariate density estimation](entangled_memory_derivation.md) | [Bundle](entangled_memory.zip) · [Code](../src/entangled_memory/) |
| [Driven dissipative Droplets for multivariate density estimation](dissipative_derivation.md) | [Bundle](dissipative_droplets.zip) · [Code](../src/dissipative_droplets/) |
| [Unequally driven Droplets with a phase-sensitive density readout](phase_droplet_derivation.md) | [Bundle](phase_droplet_experiment.zip) · [Code](../src/phase_droplet_experiment/) |
| [Learning the full multivariate square-root density with interacting Droplets](full_root_derivation.md) | [Bundle](full_root_experiment.zip) · [Code](../src/full_root_experiment/) |

## Spectral interactions and coherent memories

| Report or technical note | Materials |
|---|---|
| [Interacting Droplets with nonlinear spectral regularization](nonlinear_derivation.md) | [Bundle](nonlinear_droplets.zip) · [Code](../src/nonlinear_droplets/) |
| [Interacting Droplets with quartic mode scattering](quartic_derivation.md) | [Bundle](quartic_droplets.zip) · [Code](../src/quartic_droplets/) |
| [Dimension-dependent scattering for multivariate density estimation](scattering_channels.md) | [Bundle](scattering_channels.zip) · [Code](../src/scattering_channels/) |
| [Momentum-dependent Droplet scattering learned from higher-order correlations](momentum_derivation.md) | [Bundle](momentum_droplets.zip) · [Code](../src/momentum_droplets/) |
| [Coherent learning of joint correlations by interacting Droplets](coherent_learning.md) | [Bundle](coherent_learning.zip) · [Code](../src/coherent_learning/) |
| [One-pass adaptive sparse Droplets](adaptive_droplets.md) | [Bundle](adaptive_droplets.zip) · [Code](../src/adaptive_droplets/) |
| [Noncommuting interactions between stored Droplet correlations](stored_interactions.md) | [Bundle](stored_interactions.zip) · [Code](../src/stored_interactions/) |
| [Overlapping off-diagonal scattering between Droplet memories](overlap_scattering.md) | [Bundle](overlap_scattering.zip) · [Code](../src/overlap_scattering/) |
| [A direct density estimator from two entangled Droplets](joint_density.md) | [Bundle](joint_density.zip) · [Code](../src/joint_density/) |
| [Coherent recombination of entangled Droplet amplitudes](coherent_echo.md) | [Bundle](coherent_echo.zip) · [Code](../src/coherent_echo/) |

## Cross-scale and higher-order correlations

| Report or technical note | Materials |
|---|---|
| [Scale-dependent recombination of interacting Droplets](scale_recombination.md) | [Bundle](scale_recombination.zip) · [Code](../src/scale_recombination/) |
| [Cross-scale interactions between nonzero Droplet modes](cross_scale.md) | [Bundle](cross_scale.zip) · [Code](../src/cross_scale/) |
| [A complete graph of momentum transfers](uniform.md) | Supporting note |
| [Droplet couplings across overlapping total-momentum sectors](overlapping_sectors.md) | [Bundle](overlapping_sectors.zip) · [Code](../src/overlapping_sectors/) |
| [Coherent count controls for the actual decoded Hellinger score](bernstein.md) | Supporting note |
| [State-dependent Droplet interactions without intermediate measurement](state_dependent_droplets.md) | [Bundle](state_dependent_droplets.zip) · [Code](../src/state_dependent_droplets/) |
| [Three-body Droplet interactions from Hellinger ignorance](three_body_droplets.md) | [Bundle](three_body_droplets.zip) · [Code](../src/three_body_droplets/) |
| [Can pooling all three addresses rescue the Hellinger result?](three_body_shots.md) | Supporting note |
| [Three-body Droplet inference with growing local subspaces](correlation_droplets.md) | [Bundle](correlation_droplets.zip) · [Code](../src/correlation_droplets/) |
| [A Droplet interference filter for multivariate density estimation](droplet_noise_filter.md) | [Bundle](droplet_noise_filter.zip) · [Code](../src/droplet_noise_filter/) |
| [Noncommuting interference between learned Droplet subspaces](noncommuting_droplets.md) | [Bundle](noncommuting_droplets.zip) · [Code](../src/noncommuting_droplets/) |

## Memory, exchanges and excitation dynamics

| Report or technical note | Materials |
|---|---|
| [Growing memory Droplets for multivariate density estimation](memory_droplets.md) | [Bundle](memory_droplets.zip) · [Code](../src/memory_droplets/) |
| [Repeated Droplet writes in changing address bases](repeated_writes.md) | [Bundle](repeated_writes.zip) · [Code](../src/repeated_writes/) |
| [Cancelling low-order responses in interacting Droplets](cancelling_droplets.md) | [Bundle](cancelling_droplets.zip) · [Code](../src/cancelling_droplets/) |
| [How many correlations does a Droplet estimator need?](many_body_droplets.md) | [Bundle](many_body_droplets.zip) · [Code](../src/many_body_droplets/) |
| [Spectral rotations of interacting Droplets](spectral_rotations.md) | [Bundle](spectral_rotations.zip) · [Code](../src/spectral_rotations/) |
| [Droplet rotations on overlapping bipartitions](overlapping_cuts.md) | [Bundle](overlapping_cuts.zip) · [Code](../src/overlapping_cuts/) |
| [Growing Droplet networks with noncommuting pairwise exchanges](exchange_network.md) | [Bundle](exchange_network.zip) · [Code](../src/exchange_network/) |
| [Pair creation and annihilation in a Droplet density estimator](excitation_changing.md) | [Bundle](excitation_changing.zip) · [Code](../src/excitation_changing/) |
| [Independently readable Droplets for multivariate density estimation](readable_droplets.md) | [Bundle](readable_droplets.zip) · [Code](../src/readable_droplets/) |
| [Independent pair amplitudes in a Droplet density estimator](pair_amplitudes.md) | [Bundle](pair_amplitudes.zip) · [Code](../src/pair_amplitudes/) |

## Signs, histories and hidden interactions

| Report or technical note | Materials |
|---|---|
| [Signed Droplet interference from independent observations](signed_interference.md) | [Bundle](signed_interference.zip) · [Code](../src/signed_interference/) |
| [Signed ignorance gradients from two interacting Droplet populations](two_populations.md) | [Bundle](two_populations.zip) · [Code](../src/two_populations/) |
| [Dynamically generated correlation directions in interacting Droplets](dynamic_directions.md) | [Bundle](dynamic_directions.zip) · [Code](../src/dynamic_directions/) |
| [Coherently recombining histories in interacting Droplets](history_interference.md) | [Bundle](history_interference.zip) · [Code](../src/history_interference/) |
| [Growing quantum memory across Droplet histories](growing_memory.md) | [Bundle](growing_memory.zip) · [Code](../src/growing_memory/) |
| [Mixing overlapping output paths in interacting Droplets](output_paths.md) | [Bundle](output_paths.zip) · [Code](../src/output_paths/) |
| [Repeated interleaved exchanges between quantum Droplets](interleaved_droplets.md) | [Bundle](interleaved_droplets.zip) · [Code](../src/interleaved_droplets/) |
| [Can higher-order interference improve a Droplet density estimate?](higher_order_droplets.md) | [Bundle](higher_order_droplets.zip) · [Code](../src/higher_order_droplets/) |
| [A Droplet interaction whose first beneficial order grows with dimension](growing_order_droplets.md) | [Bundle](growing_order_droplets.zip) · [Code](../src/growing_order_droplets/) |
| [Multiple interacting Droplet excitations with overlapping histories](overlapping_histories.md) | [Bundle](overlapping_histories.zip) · [Code](../src/overlapping_histories/) |

## Transport across observations and coordinates

| Report or technical note | Materials |
|---|---|
| [Coherent interactions between two observed Droplets](observation_pairs.md) | [Bundle](observation_pairs.zip) · [Code](../src/observation_pairs/) |
| [Can transport between coordinates produce a quantum advantage in density estimation?](cross_coordinate_transport.md) | [Bundle](cross_coordinate_transport.zip) · [Code](../src/cross_coordinate_transport/) |
| [Local Hellinger risk and the price of sampling](IP_RISK.md) | Supporting note |
| [Interleaved nonlinear phases in Droplet density estimation](interleaved_transport.md) | [Bundle](interleaved_transport.zip) · [Code](../src/interleaved_transport/) |
| [Does the pooled density genuinely depend on the whole group?](GROUP_DEGREE.md) | Supporting note |
| [Which readouts can be simulated efficiently?](GROUP_RANK.md) | Supporting note |
| [Hellinger risk when every observation is read out](GROUP_RISK.md) | Supporting note |
| [Collective Droplet interference for multivariate density estimation](collective_transport.md) | [Bundle](collective_transport.zip) · [Code](../src/collective_transport/) |
| [How much of the state does the estimator use?](ALT_RANK.md) | Supporting note |
| [Which statistics remain easy to compute?](ALT_TRANSFER.md) | Supporting note |
| [Alternating row and coordinate Droplets for density estimation](alternating_transport.md) | [Bundle](alternating_transport.zip) · [Code](../src/alternating_transport/) |
| [Statistical limits of whole-coordinate exchange](LOOP_RISK.md) | Supporting note |
| [Classical simulation of a closed exchange loop](LOOP_SIM.md) | Supporting note |
| [Closed-loop Droplets for multivariate density estimation](closed_loop.md) | [Bundle](closed_loop.zip) · [Code](../src/closed_loop/) |

## Two populations, conservation and readout

| Report or technical note | Materials |
|---|---|
| [What the persistent-memory contrast measures](TWIN_RISK.md) | Supporting note |
| [Classical simulation of the persistent memory](TWIN_SIM.md) | Supporting note |
| [Two Droplet populations writing to persistent quantum memory](twin_memory.md) | [Bundle](twin_memory.zip) · [Code](../src/twin_memory/) |
| [What a classical computer can recover from nonlocal memory](HYPER_SIM.md) | Supporting note |
| [Exact sampling from the nonlocal phase memory](HYPER_RANK.md) | Supporting note |
| [Nonlocal Droplet memory with a four-body leading response](nonlocal_memory.md) | [Bundle](nonlocal_memory.zip) · [Code](../src/nonlocal_memory/) |
| [A classical sampler for the entire protected readout](GUARD_RANK.md) | Supporting note |
| [Exact classical Bell means on the connected network](GUARD_CONE.md) | Supporting note |
| [Alternating Droplet interactions with protected readout](protected_memory.md) | [Bundle](protected_memory.zip) · [Code](../src/protected_memory/) |
| [Collective charge and its measurement](WEAK_RESPONSE.md) | Supporting note |
| [Classical sampling and depth stress tests](WEAK_RANK.md) | Supporting note |
| [Droplets with an approximately conserved collective observable](weak_memory.md) | [Bundle](weak_memory.zip) · [Code](../src/weak_memory/) |
| [What a conserved redistribution network lets us simulate](FLOW_RANK.md) | Supporting note |
| [Where the evidence moves](FLOW_CURRENT.md) | Supporting note |
| [Redistributing conserved evidence between density modes](flow_memory.md) | [Bundle](flow_memory.zip) · [Code](../src/flow_memory/) |
| [A phase that isolates agreement across three independent samples](TRI_PHASE.md) | Supporting note |
| [Which parts of the repeated butterfly are difficult to simulate?](TRI_RANK.md) | Supporting note |
| [Three-sample Droplet phases and repeated butterfly exchanges](three_sample.md) | [Bundle](three_sample.zip) · [Code](../src/three_sample/) · [Demo](../examples/three_sample/) |

## Additional bundles

These contain fitted programs, decoders, tests or alternate implementations. See the related report for the measurement convention and data preparation.

- [alternating circuits](alternating_circuits.zip)
- [cancellation circuits](cancellation_circuits.zip)
- [closed loop circuits](closed_loop_circuits.zip)
- [collective circuits](collective_circuits.zip)
- [cross coordinate circuits](cross_coordinate_circuits.zip)
- [droplet noise circuits](droplet_noise_circuits.zip)
- [dynamic circuits](dynamic_circuits.zip)
- [exchange circuits](exchange_circuits.zip)
- [excitation circuits](excitation_circuits.zip)
- [flow memory circuits](flow_memory_circuits.zip)
- [flow memory demo](flow_memory_demo.zip)
- [growing memory circuits](growing_memory_circuits.zip)
- [growing order circuits](growing_order_circuits.zip)
- [higher order circuits](higher_order_circuits.zip)
- [history circuits](history_circuits.zip)
- [interleaved circuits](interleaved_circuits.zip)
- [Invariant density tests](invariant_density_tests.zip) · [Code](../src/invariant_density_tests/)
- [many body circuits](many_body_circuits.zip)
- [memory circuits](memory_circuits.zip)
- [noncommuting circuits](noncommuting_circuits.zip)
- [nonlocal memory circuits](nonlocal_memory_circuits.zip)
- [observation pair circuits](observation_pair_circuits.zip)
- [output path circuits](output_path_circuits.zip)
- [overlapping cut circuits](overlapping_cut_circuits.zip)
- [overlapping history circuits](overlapping_history_circuits.zip)
- [pair amplitude circuits](pair_amplitude_circuits.zip)
- [protected memory circuits](protected_memory_circuits.zip)
- [readable circuits](readable_circuits.zip)
- [rewrite circuits](rewrite_circuits.zip)
- [signed circuits](signed_circuits.zip)
- [spectral circuits](spectral_circuits.zip)
- [three qubit test](three_qubit_test.zip)
- [three sample circuits](three_sample_circuits.zip)
- [three sample demo](three_sample_demo.zip)
- [twin memory circuits](twin_memory_circuits.zip)
- [two population circuits](two_population_circuits.zip)
- [weak memory circuits](weak_memory_circuits.zip)
- [weak memory demo](weak_memory_demo.zip)

## Standalone OpenQASM programs

These are the top-level example programs. The bundles also include fitted, verification and diagnostic programs.

- [coherent_memory_62q.qasm](coherent_memory_62q.qasm)
- [coherent_step.qasm](coherent_step.qasm)
- [contrast_minus_none.qasm](contrast_minus_none.qasm)
- [contrast_plus_none.qasm](contrast_plus_none.qasm)
- [correlation_compact.qasm](correlation_compact.qasm)
- [correlation_fit.qasm](correlation_fit.qasm)
- [cross_density.qasm](cross_density.qasm)
- [cross_reversed.qasm](cross_reversed.qasm)
- [cross_selected.qasm](cross_selected.qasm)
- [density_AB_literal.qasm](density_AB_literal.qasm)
- [dissipative_3q.qasm](dissipative_3q.qasm)
- [droplet_collision_19q.qasm](droplet_collision_19q.qasm)
- [droplet_detector_9q.qasm](droplet_detector_9q.qasm)
- [droplet_detune_turn.qasm](droplet_detune_turn.qasm)
- [droplet_example.qasm](droplet_example.qasm)
- [droplet_turn_detune.qasm](droplet_turn_detune.qasm)
- [entangled_memory_5q.qasm](entangled_memory_5q.qasm)
- [exact_chain.qasm](exact_chain.qasm)
- [feedback_chain.qasm](feedback_chain.qasm)
- [finite_time.qasm](finite_time.qasm)
- [full_root_17q.qasm](full_root_17q.qasm)
- [full_root_exact.qasm](full_root_exact.qasm)
- [full_root_hellinger.qasm](full_root_hellinger.qasm)
- [gain_phase.qasm](gain_phase.qasm)
- [gain_test.qasm](gain_test.qasm)
- [growing_13q.qasm](growing_13q.qasm)
- [growing_9q.qasm](growing_9q.qasm)
- [joint_AB.qasm](joint_AB.qasm)
- [joint_wide.qasm](joint_wide.qasm)
- [learned_ladder_8q.qasm](learned_ladder_8q.qasm)
- [learned_mixture_13q.qasm](learned_mixture_13q.qasm)
- [live_fit.qasm](live_fit.qasm)
- [momentum_3d_8q.qasm](momentum_3d_8q.qasm)
- [momentum_6d_14q.qasm](momentum_6d_14q.qasm)
- [momentum_reverse_8q.qasm](momentum_reverse_8q.qasm)
- [noise_coherent.qasm](noise_coherent.qasm)
- [nonlinear_19q.qasm](nonlinear_19q.qasm)
- [nonlinear_witness_39q.qasm](nonlinear_witness_39q.qasm)
- [overlap_AB.qasm](overlap_AB.qasm)
- [overlap_BA.qasm](overlap_BA.qasm)
- [overlap_coherent.qasm](overlap_coherent.qasm)
- [pair_forward_coherent.qasm](pair_forward_coherent.qasm)
- [persistent_12_returns.qasm](persistent_12_returns.qasm)
- [persistent_9q.qasm](persistent_9q.qasm)
- [phase_droplet_10q.qasm](phase_droplet_10q.qasm)
- [phase_droplet_retained_12q.qasm](phase_droplet_retained_12q.qasm)
- [phase_forward_ppp.qasm](phase_forward_ppp.qasm)
- [phase_reverse_ppp.qasm](phase_reverse_ppp.qasm)
- [quartic_exchange_first_24q.qasm](quartic_exchange_first_24q.qasm)
- [quartic_scattering_first_24q.qasm](quartic_scattering_first_24q.qasm)
- [queryable_collision.qasm](queryable_collision.qasm)
- [queryable_counter.qasm](queryable_counter.qasm)
- [queryable_lookup.qasm](queryable_lookup.qasm)
- [refresh_off.qasm](refresh_off.qasm)
- [refresh_on.qasm](refresh_on.qasm)
- [scale_AB.qasm](scale_AB.qasm)
- [scale_high.qasm](scale_high.qasm)
- [scale_low.qasm](scale_low.qasm)
- [scattering_forward_16q.qasm](scattering_forward_16q.qasm)
- [scattering_forward_6q.qasm](scattering_forward_6q.qasm)
- [scattering_reverse_16q.qasm](scattering_reverse_16q.qasm)
- [scattering_reverse_6q.qasm](scattering_reverse_6q.qasm)
- [sector_density.qasm](sector_density.qasm)
- [sector_echo.qasm](sector_echo.qasm)
- [sector_negative.qasm](sector_negative.qasm)
- [sector_positive.qasm](sector_positive.qasm)
- [sector_transfer.qasm](sector_transfer.qasm)
- [small_minus.qasm](small_minus.qasm)
- [small_plus.qasm](small_plus.qasm)
- [three_fit.qasm](three_fit.qasm)
- [transient_ridge_fit.qasm](transient_ridge_fit.qasm)
- [witness_echo.qasm](witness_echo.qasm)
- [witness_flip.qasm](witness_flip.qasm)
- [witness_quarter.qasm](witness_quarter.qasm)
