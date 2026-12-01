import type { Circuit } from '../core/circuit.ts';
import type { Mat } from '../core/matrix.ts';
import { Rng } from '../core/rng.ts';
import { channelsAfter, validateNoise, type NoiseModel } from './noise.ts';
import { bitString, interpret, type Counts } from './runner.ts';
import { StateVector } from './statevector.ts';

/** Pick one Kraus operator with its Born probability and apply it. */
export function sampleKraus(s: StateVector, kraus: readonly Mat[], qs: readonly number[], rng: Rng): void {
  const rho = s.reduced(qs);
  let r = rng.next() * rho.trace()[0];
  let chosen = kraus.length - 1;
  let weight = 0;
  for (let k = 0; k < kraus.length; k++) {
    const p = kraus[k].mul(rho).mul(kraus[k].dagger()).trace()[0];
    if (p > 0) {
      chosen = k;
      weight = p;
    }
    r -= p;
    if (r < 0) break;
  }
  s.applyK(kraus[chosen], qs);
  s.scale(1 / Math.sqrt(weight));
}

/** Monte-Carlo wave-function unravelling of the noise model. */
export function runTrajectories(c: Circuit, noise: NoiseModel, shots: number, seed = 1): Counts & { meanState: (f: (s: StateVector) => number) => number } {
  validateNoise(noise);
  const rng = new Rng(seed);
  const counts: Record<string, number> = {};
  const one = (): { s: StateVector; bits: Uint8Array } => {
    const s = new StateVector(c.numQubits);
    const { bits } = interpret(c, {
      gate: (o) => {
        s.apply(o);
        for (const ch of channelsAfter(o, noise)) sampleKraus(s, ch.kraus, ch.qubits, rng);
      },
      measure: (q) => {
        const v = s.measure(q, rng);
        return noise.readout && rng.next() < noise.readout ? ((1 - v) as 0 | 1) : v;
      },
      reset: (q) => s.reset(q, rng),
    });
    return { s, bits };
  };
  for (let k = 0; k < shots; k++) {
    const key = bitString(one().bits);
    counts[key] = (counts[key] ?? 0) + 1;
  }
  return {
    shots,
    counts,
    method: 'Monte-Carlo trajectories',
    meanState: (f) => {
      let t = 0;
      for (let k = 0; k < shots; k++) t += f(one().s);
      return t / shots;
    },
  };
}
