# Algorithms

Conventions: qubit 0 is the least significant bit of a basis index, printed bit strings put the highest index on the left, and a gate stores its controls apart from its base gate, so a CNOT is `x` with one control.

## OpenQASM front end

`qasm/lexer.ts` and `qasm/parser.ts` build a syntax tree. `qasm/elaborate.ts` runs it: loops over constants are unrolled, subroutines and gate definitions are inlined, and modifiers act on the expanded gate list (`ctrl` adds a control to every gate including global phases, `inv` reverses and inverts, a fractional `pow` takes the principal power of the matrix). Classical variables start as compile-time values. When one is assigned from a measurement, or inside a branch that depends on one, elaboration restarts with that variable in a run-time slot. `1/2` is integer division in integer contexts and one half in angles and exponents. `U`, `u2` and `u3` follow the phase conventions of the OpenQASM 3.0 text.

Gates outside `stdgates.inc` that are accepted after an include: `sxdg`, `u`, `cu1`, `cu3`, `ccz`, `c3x`, `c4x`, `csx`, `rxx`, `ryy`, `rzz`, `iswap`, `u0`. A program may redefine them.

## Simulators

| Module | Method |
| --- | --- |
| `sim/statevector.ts` | typed arrays, separate kernels for diagonal, controlled and 4x4 gates; fusion collects blocks on up to two qubits and multiplies them when a cost model says one dense pass is cheaper |
| `sim/density.ts` | the matrix as a state of 2n qubits; channels as superoperators; each measurement splits the run into branches that are merged again when their classical memory agrees |
| `sim/trajectory.ts` | one Kraus operator drawn per channel with its Born probability |
| `sim/tableau.ts` | Aaronson-Gottesman with 32-bit packed rows |
| `sim/stabrank.ts` | T gates become magic-state gadgets; ancillas are paired so that t gates cost 2^ceil(t/2) stabilizer states in CH form with exact phases |
| `sim/mps.ts` | mixed canonical form, one-sided Jacobi SVD; the product of kept weights estimates the fidelity |
| `sim/tensor.ts` | noisy greedy contraction orders followed by tree rotations |
| `sim/dd.ts` | vector and matrix decision diagrams with snapped edge weights |
| `sim/pathsum.ts` | phase polynomial modulo 8 and XOR outputs, reduced by the elimination, omega and HH rules of Amy (2018) |

## Compiler

- One qubit: ZYZ angles. Two qubits: Cartan decomposition through the magic basis, coordinates moved into the Weyl chamber, then a template with 0 to 3 CNOTs whose own decomposition supplies the one-qubit corrections.
- n qubits: cosine-sine decomposition and demultiplexing (Shende, Bullock, Markov 2006); uniformly controlled rotations by Gray code.
- Multi-controlled gates: Barenco et al. lemmas 7.2 and 7.3 with borrowed qubits, and a quadratic ladder of controlled phases when there are none.
- Clifford synthesis: the tableau is reduced to the identity one qubit at a time.
- ZX: fusion, identity removal, local complementation, pivoting, gadget pivoting, gadget fusion and boundary pivoting; extraction after Backens et al. (2021).
- Routing: a look-ahead swap heuristic with decay after Li, Ding and Xie (2019); several starting layouts improved by forward and backward passes. `unroute` relabels the result so it can be compared with the input.

## Error correction

`qec/dem.ts` pushes each elementary fault of a noisy circuit through it as a Pauli frame and merges faults with equal symptoms. Weights are `ln((1-p)/p)` rounded to 1/1024. The matching decoder treats a pair of defects as joined directly or both through the boundary, whichever is cheaper, so only one extra vertex is needed when their number is odd. The union-find decoder grows odd clusters along weighted edges, then peels a spanning forest.

The text format of an error model is one mechanism per line, for example `error(0.01) D0 D3 L0`.
