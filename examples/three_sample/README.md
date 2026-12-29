# Seven-qubit density example

This example runs a connected butterfly with three coherent sweeps, nine interaction edges per sweep, 162 CX gates before routing and seven terminal measurements. The file threefold.qasm is an OpenQASM 2 circuit. It uses ideal logical gates. The reference values here come from simulation. The [IBM Fez study](../../hardware/) includes this input as an implementation check alongside 24 samples with known densities.

The input is 256 three-dimensional observations at the centers of eight cells. The first coordinate is the low bit of the cell index. In reference.json the three lists under input_counts contain the counts in each 86-, 85- and 85-row split. The root field contains orthonormal Walsh coefficients of the square-root pilot in address order. The modes array gives the Walsh address on each qubit. Initial means and phases are frozen before any shots. The main package includes tri_demo.py to rebuild the rows, pilot and gate sequence from scratch.

Run the standard-library decoder on the provided 64 simulated shots with `python -I decode.py`. To use a different readout, supply a JSON dictionary of counts via `python -I decode.py counts.json`. Each key must have seven binary digits printed from c6 to c0, so the rightmost bit is wire 0. Keep every outcome. A legal example of the format is {"0000000": 45, "0010100": 19}.

The decoder returns seven measured means, seven gains that sum to 4.55 and eight normalized cell masses. Multiply the masses by eight for density heights. The exact field in reference.json uses the ideal means before decoding. New finite-shot counts normally give different masses.
