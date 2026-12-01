// Repeat until two ancillas both read 0, counting the attempts at run time.
OPENQASM 3.0;
include "stdgates.inc";
qubit target;
qubit[2] anc;
bit[2] flags = "11";
int tries = 0;
def attempt(qubit t, qubit[2] a) -> bit {
  bit r;
  reset a;
  h a;
  ccx a[0], a[1], t;
  s t;
  ccx a[0], a[1], t;
  h a;
  r = measure a[0];
  return r;
}
while (flags != 0 && tries < 20) {
  flags[0] = attempt(target, anc);
  flags[1] = measure anc[1];
  tries += 1;
}
