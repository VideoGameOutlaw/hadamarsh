OPENQASM 3.0;
include "stdgates.inc";
const int n = 4;
qubit[n] q;
for int i in [n-1:-1:0] {
  h q[i];
  for int j in [i-1:-1:0] { cp(pi/2**(i-j)) q[j], q[i]; }
}
swap q[0], q[3];
swap q[1], q[2];
