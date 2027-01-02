# K48 · IBM Kingston pooled-visibility replication

The paper and results cover one independent 48-source suite, with a single scout, a 48-source pilot and an adaptive hardware refinement. The earlier 24-source experiment supplied the candidate method. None of those observations is in K48. This bundle contains synthetic source definitions and the already completed hardware results. No API key, account identifier or account-wide quota totals are included. The recorded job IDs and the local profile alias do not confer IBM access.

## Start here

Read protocol.md for the frozen rules and scores.json for numerical output. In scores.json the field H.mean is the mean of individual Hellinger distances. H2 is their mean square. Intervals use quantum minus comparator. Negative values favor Kingston. The wins column is meaningful when a comparator is used. The median in the method name refers to an exploratory posterior geometric median. It differs from median error across test sources.

With Python 3.12, NumPy 2.6.0 and SciPy 1.18.1, from the extracted K48 directory run

    sha256sum --check --quiet SHA256SUMS
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python replay.py
    python -c 'import score; score.calc()'

Both commands run offline. The second repeats the 512 classical suites and takes longer. Timing values are measurements on the original system. Different numerical libraries can change optimization, ties and rounding. Replay checks use the actual saved pilot angles for reconstruction because they determined the hardware circuit.

## Design and evidence

- freeze.json contains a salted source commitment and the hashes of the protocol, source helper, layout and primary estimator code. Its own SHA-256 is the IBM tag. sealed.json now contains the revealed simulated source parameters, salt and graph labels. The release is needed for scoring. Source-specific angles are absent from fit.py and classic.py. The seal establishes file consistency and timing relative to IBM jobs. It cannot prove that no person inspected a file.
- run.json has the three job receipts, timestamps, line rankings, pilot fits, packed observation counts, control counts, shot manifest, usage, and clock measurements. The saved data are per-line count aggregates. The verification checks these against returned shot records. They do not retain full shot sequences or all correlations. quantum.json contains the raw and projected fits. locked.json records the primary files hashed before scoring.
- ideal.json records the independent computer-generated observation counts, dataset hash, estimates, isolated process timings and 11 warm runs. Each method consumes identical labels. The primary timing includes source simulation and input generation through output. direct.json is a separate physical control from ten other hardware lines. The jobs were shared, so its acquisition time cannot be interpreted as an independent IBM benchmark.
- geometric.json and extra/ document the additional posterior mean-H sensitivity calculation. This fit was computed before scoring and was outside the frozen set. extra_fit.py generated the estimates. The analysis also shows the effects of Monte Carlo replication and of graph projection.
- For fresh synthetic validation, run python dry.py and python rehearse.py with Qiskit 2.6.3 and qiskit-ibm-runtime 0.53.0. Neither script submits jobs. The rehearsal uses mock outcomes and a temporary source suite. Its generated metrics are separate from the experimental results.
- The optional readback.py requires permission to access the original IBM jobs and the named local profile. It retrieves existing results using a second count-decoding path. It never submits a new job.
- live.py is the archived hardware runner and requires explicit --execute. Do not run it for a replay. It refuses to submit a completed study again. The original directory also contained development files that are not required for the frozen experiment. There is no dependency on a private source file outside this archive.

## Reproduce the report

Use python scoretable.py, then run pdflatex -halt-on-error report.tex twice. Install the LaTeX packages listed in top.tex. Exact source numbers, Monte Carlo and freeze logs remain in JSON. General nonparametric density estimation on other families remains outside the scope of this experiment.

For a separate gate-level check, run python statecheck.py with Qiskit. It builds the source gates from the revealed parameters, measures the analytic probabilities using Statevector, and checks the Hellinger distances using the affinity formula instead of the primary distance formula. No QPU access is used. The largest per-item difference was below 2 × 10⁻¹³. The JSON files retain the original job IDs and study-specific charges.


## Public release

The original pre-scoring manifest is retained verbatim as `locked-original.json`. This public copy of `run.json` omits account-wide quotas and consumption outside this experiment. The omitted fields are `usage_after`, `runs[*].usage`, and `jobs[*].usage_before`. The three job charges, operation counts, fits, timings, and primary estimate hashes are unchanged. The public replay manifest `locked.json` records the resulting file hash and identifies the edit. The original pre-run commitment `freeze.json` and its inputs remain byte-for-byte identical. In the supplementary report source, six table input lines use braces in place of trailing spaces. The archived report PDF is unchanged. Rebuilding the report can change the PDF metadata and checksum, so verify the release checksums before rebuilding.

Never run the archived acquisition scripts with optimization options such as `python -O` or `PYTHONOPTIMIZE`. They use assertions for safety checks. Only the offline replay and validation commands above are needed to check the results.
