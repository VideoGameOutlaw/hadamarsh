# Hadamarsh

Hadamarsh is a quantum computing laboratory in strict TypeScript with no runtime dependencies: it reads OpenQASM, simulates circuits in nine different ways, compiles them while checking every pass, and decodes surface codes.

[Open the live demo](https://videogameoutlaw.github.io/hadamarsh/)

![Grover search drawn by the command line tool](docs/grover3.svg)

> Built by Claude Opus 5.5, published as an experiment.

## What is inside

- **Languages.** OpenQASM 3 (subset) and OpenQASM 2 parsers with located error messages and spelling hints, a circuit representation with classical control, and printers for both versions.
- **Simulators.** State vector with gate fusion, density matrix with Kraus channels, Monte-Carlo trajectories, stabilizer tableau, stabilizer rank for a few T gates, matrix product state with a running fidelity estimate, decision diagrams, tensor-network contraction with an order search, and Feynman/Clifford+T path sums.
- **Compiler.** KAK and quantum Shannon decomposition, multi-controlled gates with borrowed qubits, Clifford synthesis, Ross-Selinger Rz approximation in exact ring arithmetic, ZX rewriting with circuit extraction, peephole and two-qubit block resynthesis, SABRE-style routing, and an equivalence checker that certifies passes.
- **Error correction.** CSS codes, repetition and rotated surface codes, detector error models from noisy circuits, an exact matching decoder on a blossom algorithm written from scratch, a union-find decoder, and threshold plots with Wilson intervals.
- **Algorithms.** QFT, phase estimation, Grover, Shor for small numbers, VQE and QAOA with adjoint gradients, Trotter evolution, teleportation, CHSH, quantum walk.
- **Studio.** A static page with a circuit editor that stays in step with its OpenQASM text, live amplitude, Bloch and entanglement views, step-by-step ZX rewriting, and a surface-code sandbox.

## Run it

Node 22.18 or newer. There is nothing to install for the command line apart from the repository.

```
node src/cli/main.ts run examples/teleport.qasm --shots 1000
node src/cli/main.ts run examples/ghz200.qasm --shots 5
node src/cli/main.ts run examples/bell.qasm --noise p1=0.01,p2=0.02,readout=0.01
node src/cli/main.ts simulate examples/grover3.qasm --sim tensor --amplitude 101
node src/cli/main.ts compile examples/qft4.qasm --device line-5 --basis cz
node src/cli/main.ts compile examples/qft4.qasm --basis clifford+t --epsilon 1e-8 -o out.qasm
node src/cli/main.ts check examples/qft4.qasm out.qasm
node src/cli/main.ts decode --code surface --d 3,5,7 --p 0.08,0.1,0.12 --shots 5000 --plot threshold.svg
node src/cli/main.ts draw examples/adder.qasm -o adder.svg
```

`--help` lists every option. `check` exits with 0 for equal, 1 for different and 2 for undecided. Run on its own, `check` has no tolerance option: its numerical comparison calls two circuits equal when their largest entry difference is below a fixed 1e-8, so a circuit compiled with a looser `--epsilon` (the default 1e-6, for instance) is certified by `compile` against its own error bound and still reported as different by `check`. Bad usage exits with 64 and bad input with 65.

To build the page and the compiled command line:

```
npm ci
npm run build
npm start            # serves the studio on http://localhost:8123
```

## Test it

```
npm run typecheck
npm test             # Node's own test runner, no browser
npm run test:oracle  # independent Python checker, standard library only
npm run test:planted # plants one bug at a time and expects the tests to fail
npm run bench
npm run test:browser # needs Playwright and a build; CI runs it
```

The suite compares every simulator with a naive dense-matrix product and with the others on random circuits, 3000 of them for the state vector. It checks traces, positivity and unitarity; decodes every syndrome of small codes against exhaustive search; runs 50000 random graphs through the matching code against a subset dynamic program and its own dual certificate; contracts ZX diagrams by brute force after each single rewrite; and feeds 20000 damaged programs to the parser. The Python oracle shares no code with the TypeScript: it has its own parser, its own gate matrices and its own matching.

## How it works

More detail is in [docs/algorithms.md](docs/algorithms.md). In short:

**Certified compilation.** Each pass maps a circuit to a circuit, and the checker compares the two, segment by segment between measurements. Clifford segments are compared exactly by tableau. Otherwise the product of one circuit with the inverse of the other is rewritten in the ZX-calculus; if it reaches bare wires, or a Clifford diagram whose extracted tableau is the identity, that is an exact proof. Path-sum reduction comes next, then a dense comparison up to 8 qubits, then decision diagrams. The report says which method was used and whether it is exact, numerical or only evidence. A pass that is found to differ stops the compilation.

**Rz approximation.** Finding a Clifford+T word near a rotation means finding a point of Z[omega] inside a thin sliver whose conjugate lies in a disk. Hadamarsh treats this as a closest-vector problem: it scales the four-dimensional lattice so that the region becomes round, reduces it with LLL in 420-bit fixed point, and lists the points nearest the centre. Each point leaves a norm equation over Z[sqrt 2], solved with BigInt arithmetic when the norm factors easily. The resulting exact matrix is peeled into H and T syllables.

**Matching.** Defects are joined to each other and to the boundary by shortest paths. The perfect matching of least weight comes from Edmonds' algorithm with integer dual variables, so each answer carries a certificate: the dual objective equals the weight.

**ZX extraction.** Diagrams are kept as Z spiders joined by Hadamard edges. After simplification, circuits are read back from the outputs: phases and CZs are peeled off, row operations over GF(2) become CNOTs, and phase gadgets that block the way are pivoted aside.

## Measurements

Surface code, independent bit flips, perfect syndrome measurement, exact matching, 10000 shots per point:

![Logical error rate against physical error rate](docs/threshold.svg)

Distances 7 and 9 cross near 0.090. Smaller runs of 2000 shots put the crossing of distances 5 and 7 near 0.033 for phenomenological noise and near 0.008 for circuit noise. These are crossings of small patches with limited statistics, not extrapolated thresholds; the intervals printed by the tool show how wide the uncertainty is.

Timings from `npm run bench` on a busy Intel Xeon E5-1680 v2 from 2013, so read them as an order of magnitude:

| Task (Node v22.23.1, one thread) | Time |
| --- | ---: |
| state vector, 16 qubits, 395 gates, no fusion | 160 ms |
| state vector, 16 qubits, 395 gates, fusion | 99 ms |
| state vector, 20 qubits, 495 gates, no fusion | 2.69 s |
| state vector, 20 qubits, 495 gates, fusion | 845 ms |
| state vector, 22 qubits, 545 gates, no fusion | 11.78 s |
| state vector, 22 qubits, 545 gates, fusion | 3.74 s |
| stabilizer tableau, 1000 qubits, 10000 Clifford gates | 203 ms |
| matrix product state, 60 qubits, 6 brick layers, bond 64, largest bond 8 | 149 ms |
| tensor network, one amplitude, 30 qubits, 8 brick layers, 2^15.6 multiplications | 737 ms |
| stabilizer rank, 20 qubits, 16 T gates, one amplitude, 256 terms | 54 ms |
| Rz approximation to 0.00001, average of 10 angles, 49.8 T gates (total time of 10) | 73 ms |
| Rz approximation to 1e-10, average of 10 angles, 100.6 T gates (total time of 10) | 122 ms |
| Rz approximation to 1e-20, average of 10 angles, 202.0 T gates (total time of 10) | 237 ms |
| quantum Shannon decomposition, 6 qubits, 2208 CNOTs | 484 ms |
| compile QFT on 8 qubits, level 2, every pass certified, 68 to 68 two-qubit gates, certified true | 83 ms |
| compile QFT on 8 qubits for a 3x3 grid, 15 swaps, certified true | 101 ms |
| ZX full simplification, 10 qubits, 2000 random Clifford+T gates, T count 405 to 217 | 270 ms |
| exact matching, surface code d=5, p=0.08, 300 syndromes | 22 ms |
| union-find, surface code d=5, p=0.08, 300 syndromes | 11 ms |
| exact matching, surface code d=9, p=0.08, 300 syndromes | 63 ms |
| union-find, surface code d=9, p=0.08, 300 syndromes | 23 ms |
| exact matching, surface code d=13, p=0.08, 300 syndromes | 197 ms |
| union-find, surface code d=13, p=0.08, 300 syndromes | 46 ms |

## Limitations

- The OpenQASM 3 subset has no timing, calibration, arrays, `input`/`output`, `switch`, `break`, `continue`, `end` or physical qubits. Integers are JavaScript numbers and do not wrap at their declared width. Gate angles, loop ranges and indices must be known at compile time. A subroutine may not return from inside a measurement-dependent branch.
- The state vector stops at 24 qubits and density matrices at 11. Everything runs on one thread in double precision.
- Equivalence is always up to a global phase. ZX and path-sum rewriting are incomplete for universal circuits: failing to prove equality proves nothing, and wide non-Clifford pairs can end as undecided or as evidence from random inputs.
- Routing works on gates, measurements and resets, not on classical control. A routed circuit with gates after a measurement is not certified. Device models have no directions, error rates or crosstalk.
- Optimisation level 3 minimises T gates and may add two-qubit gates. After one-qubit fusion the T column of the report counts only bare T gates, because the others have been absorbed into u gates.
- The quantum Shannon decomposition omits the two refinements that lower its CNOT count further: 24 for three qubits and 120 for four.
- The Rz approximation skips candidates whose norm is hard to factor, so its T counts are close to 3 log2(1/eps) rather than proven minimal. Solovay-Kitaev is not included.
- Decoders take graph-like models only. Circuit noise covers a Z-basis memory experiment with noiseless idling, X-type detectors are not used, and parallel edges that disagree about the logical bit keep only the likelier one.
- The studio simulates at most 10 qubits and shows one sampled run when a circuit measures.

## License

MIT
