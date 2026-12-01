"""Independent check with nothing but the Python standard library.

It parses the OpenQASM 2 the project prints with its own small parser, multiplies
gates with Python complex numbers, and recomputes matchings by dynamic programming
over subsets. No code is shared with the TypeScript."""
import ast, cmath, itertools, json, math, pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = 1 / math.sqrt(2)


def u3(t, f, l):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return [[c, -cmath.exp(1j * l) * s], [cmath.exp(1j * f) * s, cmath.exp(1j * (f + l)) * c]]


def rot(axis, a):
    c, s = math.cos(a / 2), math.sin(a / 2)
    return {"x": [[c, -1j * s], [-1j * s, c]], "y": [[c, -s], [s, c]], "z": [[c - 1j * s, 0], [0, c + 1j * s]]}[axis]


FIXED = {
    "id": [[1, 0], [0, 1]], "x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]], "z": [[1, 0], [0, -1]], "h": [[R, R], [R, -R]],
    "s": [[1, 0], [0, 1j]], "sdg": [[1, 0], [0, -1j]], "t": [[1, 0], [0, cmath.exp(0.25j * math.pi)]], "tdg": [[1, 0], [0, cmath.exp(-0.25j * math.pi)]],
    "sx": [[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]],
}


def number(text):
    tree = ast.parse(text.strip(), mode="eval")
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant): return float(n.value)
        if isinstance(n, ast.Name) and n.id == "pi": return math.pi
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b, ast.Div: a / b if b else 0}[type(n.op)]
        raise ValueError(text)
    return ev(tree)


def parse(text):
    n, ops = 0, []
    for line in re.sub(r"//.*", "", text).replace("\n", " ").split(";"):
        line = line.strip()
        if not line or line.startswith(("OPENQASM", "include", "creg", "barrier")): continue
        m = re.match(r"qreg (\w+)\[(\d+)\]", line)
        if m:
            n += int(m.group(2)); continue
        m = re.match(r"(\w+)(?:\(([^)]*)\))?\s+(.*)$", line)
        ops.append((m.group(1), [number(p) for p in m.group(2).split(",")] if m.group(2) else [], [int(q) for q in re.findall(r"\[(\d+)\]", m.group(3))]))
    return n, ops


def single(name, p):
    if name in FIXED: return FIXED[name]
    if name in ("rx", "ry", "rz"): return rot(name[1], p[0])
    if name in ("u1", "p"): return [[1, 0], [0, cmath.exp(1j * p[0])]]
    if name in ("u3", "u"): return u3(*p)
    return None


def apply(state, name, p, qs):
    if name == "swap":
        a, b = qs
        return [state[i if (i >> a & 1) == (i >> b & 1) else i ^ (1 << a) ^ (1 << b)] for i in range(len(state))]
    if name == "cswap":
        c, a, b = qs
        return [state[i if not i >> c & 1 or (i >> a & 1) == (i >> b & 1) else i ^ (1 << a) ^ (1 << b)] for i in range(len(state))]
    controls, base = 0, name
    if single(base, p) is None:
        base = {"cu1": "u1", "cu3": "u3", "ccx": "x"}.get(name, name[1:])
        controls = 2 if name == "ccx" else 1
    m = single(base, p)
    if m is None: raise ValueError(name)
    t = qs[-1]
    out = list(state)
    for i in range(len(state)):
        if i >> t & 1 or not all(i >> c & 1 for c in qs[:controls]): continue
        j = i | 1 << t
        out[i] = m[0][0] * state[i] + m[0][1] * state[j]
        out[j] = m[1][0] * state[i] + m[1][1] * state[j]
    return out


def run(text, basis=0):
    n, ops = parse(text)
    s = [0j] * 2 ** n
    s[basis] = 1
    for o in ops: s = apply(s, *o)
    return s


def distance_up_to_phase(a, b):
    ip = sum(x.conjugate() * y for x, y in zip(a, b))
    if abs(ip) < 1e-9: return max(abs(x - y) for x, y in zip(a, b))
    ph = ip / abs(ip)
    return max(abs(x * ph - y) for x, y in zip(a, b))


def check_state(c):
    return distance_up_to_phase(run(c["qasm"]), [complex(a, b) for a, b in zip(c["re"], c["im"])]) < 1e-9


def check_equal(c):
    n, _ = parse(c["a"])
    a = [x for k in range(2 ** n) for x in run(c["a"], k)]
    b = [x for k in range(2 ** n) for x in run(c["b"], k)]
    return distance_up_to_phase(a, b) < 1e-7


def check_stabilizers(c):
    s = run(c["qasm"])
    for row in c["rows"]:
        v = list(s)
        for q, p in enumerate(row[1:]):
            if p != "I": v = apply(v, p.lower(), [], [q])
        sign = -1 if row[0] == "-" else 1
        if max(abs(x - sign * y) for x, y in zip(v, s)) > 1e-9: return False
    return True


def matmul(a, b): return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
def dag(a): return [[a[j][i].conjugate() if isinstance(a[j][i], complex) else a[j][i] for j in range(len(a))] for i in range(len(a[0]))]


def embed(m, qs, n):
    size = 2 ** n
    out = [[0j] * size for _ in range(size)]
    for col in range(size):
        sub = sum((col >> q & 1) << k for k, q in enumerate(qs))
        rest = col & ~sum(1 << q for q in qs)
        for r in range(len(m)):
            out[rest | sum((r >> k & 1) << q for k, q in enumerate(qs))][col] = complex(m[r][sub])
    return out


def channel(rho, ks, qs, n):
    size = 2 ** n
    out = [[0j] * size for _ in range(size)]
    for k in ks:
        e = embed(k, qs, n)
        t = matmul(matmul(e, rho), dag(e))
        for i in range(size):
            for j in range(size): out[i][j] += t[i][j]
    return out


def scale(m, f): return [[f * x for x in r] for r in m]
def kron(a, b): return [[x * y for x in ra for y in rb] for ra in a for rb in b]


def check_density(c):
    n, ops = parse(c["qasm"])
    size = 2 ** n
    rho = [[1 + 0j if i == j == 0 else 0j for j in range(size)] for i in range(size)]
    p1, p2, amp, ph = (c["noise"][k] for k in ("p1", "p2", "amp", "phase"))
    P = [FIXED[k] for k in ("id", "x", "y", "z")]
    for name, params, qs in ops:
        cols = []
        for b in range(size):
            s = [0j] * size
            s[b] = 1
            cols.append(apply(s, name, params, qs))
        u = [[cols[j][i] for j in range(size)] for i in range(size)]
        rho = matmul(matmul(u, rho), dag(u))
        if len(qs) == 1: rho = channel(rho, [scale(P[0], math.sqrt(1 - p1))] + [scale(x, math.sqrt(p1 / 3)) for x in P[1:]], qs, n)
        else: rho = channel(rho, [scale(kron(P[b], P[a]), math.sqrt(1 - p2 if a == b == 0 else p2 / 15)) for a, b in itertools.product(range(4), repeat=2)], qs, n)
        for q in qs:
            rho = channel(rho, [[[1, 0], [0, math.sqrt(1 - amp)]], [[0, math.sqrt(amp)], [0, 0]]], [q], n)
            rho = channel(rho, [[[1, 0], [0, math.sqrt(1 - ph)]], [[0, 0], [0, math.sqrt(ph)]]], [q], n)
    return all(abs(rho[i][i].real - c["diag"][i]) < 1e-9 for i in range(size))


def check_rz(c):
    m = [[1, 0], [0, 1]]
    for g in c["gates"]: m = matmul(FIXED[g], m)
    ph = cmath.exp(0.25j * math.pi * c["phase8"])
    want = rot("z", c["angle"])
    d = [[m[i][j] * ph - want[i][j] for j in range(2)] for i in range(2)]
    # Operator norm of a 2x2 matrix from its Gram matrix.
    g = matmul(dag([[complex(x) for x in r] for r in d]), d)
    tr, det = (g[0][0] + g[1][1]).real, (g[0][0] * g[1][1] - g[0][1] * g[1][0]).real
    return math.sqrt(max(0, (tr + math.sqrt(max(0, tr * tr - 4 * det))) / 2)) <= c["eps"] + 1e-12


def check_decode(c, dem):
    boundary = dem["nodes"] - 1
    syn = [0] * dem["nodes"]
    weight = 0
    for e in c["edges"]:
        a, b, w = dem["edges"][e]
        syn[a] ^= 1
        syn[b] ^= 1
        weight += w
    if syn[:boundary] != c["syndrome"]: return False
    # Floyd-Warshall distances that never pass through the boundary, then matching over subsets.
    if "dist" not in dem:
        k = dem["nodes"]
        d = [[0 if i == j else math.inf for j in range(k)] for i in range(k)]
        for a, b, w in dem["edges"]: d[a][b] = d[b][a] = min(d[a][b], w)
        for m in range(boundary):
            for i in range(k):
                for j in range(k): d[i][j] = min(d[i][j], d[i][m] + d[m][j])
        dem["dist"] = d
    d = dem["dist"]
    defects = [i for i, v in enumerate(c["syndrome"]) if v]
    best = {0: 0}
    for mask in range(1, 2 ** len(defects)):
        i = (mask & -mask).bit_length() - 1
        rest = mask ^ 1 << i
        v = best[rest] + d[defects[i]][boundary]
        for j in range(i + 1, len(defects)):
            if rest >> j & 1: v = min(v, best[rest ^ 1 << j] + d[defects[i]][defects[j]])
        best[mask] = v
    return best[2 ** len(defects) - 1] == weight


def main():
    seed, count = (sys.argv + ["1", "300"])[1:3] if len(sys.argv) >= 3 else ("1", "300")
    text = subprocess.run(["node", "--disable-warning=ExperimentalWarning", str(ROOT / "tools" / "dump-cases.ts"), seed, count], capture_output=True, text=True, check=True).stdout
    tally, bad, dem = {}, 0, None
    for line in text.splitlines():
        c = json.loads(line)
        kind = c["kind"]
        if kind == "dem":
            dem = c
            continue
        ok = check_decode(c, dem) if kind == "decode" else globals()["check_" + kind](c)
        tally[kind] = tally.get(kind, 0) + 1
        if not ok:
            bad += 1
            print("MISMATCH", line[:400])
    print(", ".join(f"{v} {k}" for k, v in sorted(tally.items())), "cases;", bad, "mismatches")
    sys.exit(1 if bad else 0)


main()
