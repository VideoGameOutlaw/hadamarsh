const head = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n';
export const SAMPLES: { name: string; text: string }[] = [
  { name: 'Three-qubit GHZ with a phase', text: `${head}qubit[3] q;\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nt q[2];\nrx(pi/3) q[0];\n` },
  { name: 'Bell pair', text: `${head}qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n` },
  { name: 'Fourier transform of |5>', text: `${head}const int n = 4;\nqubit[n] q;\nx q[0];\nx q[2];\nfor int i in [n-1:-1:0] {\n  h q[i];\n  for int j in [i-1:-1:0] { cp(pi/2**(i-j)) q[j], q[i]; }\n}\nswap q[0], q[3];\nswap q[1], q[2];\n` },
  { name: 'Grover search for 101', text: `${head}qubit[3] q;\ngate oracle a, b, d { x b; ctrl(2) @ z a, b, d; x b; }\ngate diffuse a, b, d { h a; h b; h d; x a; x b; x d; ctrl(2) @ z a, b, d; x a; x b; x d; h a; h b; h d; }\nh q;\nfor int i in [1:2] {\n  oracle q[0], q[1], q[2];\n  diffuse q[0], q[1], q[2];\n}\n` },
  { name: 'Teleportation', text: `${head}qubit[3] q;\nbit[2] m;\nry(1.2) q[0];\nh q[1];\ncx q[1], q[2];\ncx q[0], q[1];\nh q[0];\nm[0] = measure q[0];\nm[1] = measure q[1];\nif (m[1]) x q[2];\nif (m[0]) z q[2];\n` },
  { name: 'Toffoli in Clifford+T', text: `${head}qubit[3] q;\nh q[2];\ncx q[1], q[2];\ntdg q[2];\ncx q[0], q[2];\nt q[2];\ncx q[1], q[2];\ntdg q[2];\ncx q[0], q[2];\nt q[1];\nt q[2];\nh q[2];\ncx q[0], q[1];\nt q[0];\ntdg q[1];\ncx q[0], q[1];\n` },
];
