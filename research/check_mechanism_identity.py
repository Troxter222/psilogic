"""Exact finite checks for RESEARCH_DIRECTION.md; not a convergence proof."""

from fractions import Fraction as F


def main():
    eta = F(1, 10)
    branches = [(F(1, 2), F(3), F(1)), (F(1, 2), F(-1), F(19, 20))]
    assert sum(p * d for p, d, trust in branches) == 1
    mean_trust = sum(p * trust for p, d, trust in branches)
    assert mean_trust == F(39, 40)
    base = sum(p * (1 - eta * d) ** 2 / 2 for p, d, trust in branches)
    gated = sum(p * (1 - eta * trust * d) ** 2 / 2 for p, d, trust in branches)
    constant = sum(p * (1 - eta * mean_trust * d) ** 2 / 2 for p, d, trust in branches)
    linear = sum(p * (1 - trust) * d for p, d, trust in branches)
    curvature = sum(p * (1 - trust**2) * d**2 for p, d, trust in branches)
    assert gated - base == eta * linear - eta**2 * curvature / 2
    assert base == F(17, 40)
    assert gated - base == -F(439, 160000)
    assert constant - base == F(81, 64000)

    # Nonuniform block damping can increase positive-semidefinite curvature.
    def objective(v):
        return (v[0] - v[1]) ** 2 / 2

    d = (F(1), F(1))
    u = (F(1), F(19, 20))
    assert objective(tuple(-eta * z for z in d)) == 0
    assert objective(tuple(-eta * t * z for t, z in zip(u, d))) == eta**2 / 800

    # Check the full matrix identity with off-diagonal curvature and many
    # rational states, directions and distinct block multipliers.
    checked = 0
    for cross in [F(-1), F(0), F(1, 2)]:
        def qform(v):
            return v[0] ** 2 + 2 * cross * v[0] * v[1] + v[1] ** 2

        for x in [(F(0), F(0)), (F(1), F(-2))]:
            h = (x[0] + cross * x[1], cross * x[0] + x[1])
            for d in [(F(1), F(1)), (F(-3), F(2))]:
                for u in [(F(1), F(19, 20)), (F(39, 40), F(39, 40))]:
                    ud = tuple(t * z for t, z in zip(u, d))
                    base_x = tuple(a - eta * z for a, z in zip(x, d))
                    gate_x = tuple(a - eta * z for a, z in zip(x, ud))
                    lhs = (qform(gate_x) - qform(base_x)) / 2
                    rhs = eta * sum(a * (b - c) for a, b, c in zip(h, d, ud))
                    rhs += eta**2 * (qform(ud) - qform(d)) / 2
                    assert lhs == rhs
                    checked += 1
    print(f"PASS: {checked} exact matrix identities and both worked examples.")
    print(f"Expected losses: base={base}, gated={gated}, constant={constant}")


if __name__ == "__main__":
    main()
