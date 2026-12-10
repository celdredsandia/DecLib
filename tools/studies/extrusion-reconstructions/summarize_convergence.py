"""Table of the finest-grid rates of results/convergence-<grid>-<mapping>.txt.

Usage: python summarize_convergence.py [results dir] [velocity order]
For each grid kind, mapping, dimension and degree: the last rate of L_X alpha
(and of i_X alpha for k >= 1) per reconstruction, flux velocity, at the given
velocity order (default 6).
"""

import pathlib
import sys


def main():
    here = pathlib.Path(__file__).resolve().parent
    results = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results"
    vo = sys.argv[2] if len(sys.argv) > 2 else "6"
    print(f"# finest-grid rates, flux velocity, velocity order {vo}: i_X / L_X")
    print(f"{'grid':<14} {'mapping':<9} {'n':<2} {'k':<2} {'centered':<13} {'weno3':<13} {'weno5':<13}")
    for grid in ("periodic", "primal", "dual", "shifted_dual", "shifted_both"):
        for m in ("straight", "twisted"):
            path = results / f"convergence-{grid}-{m}.txt"
            if not path.exists():
                continue
            rows = {}
            for line in path.read_text().splitlines():
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                head = parts[0].split()
                if len(head) != 5 or head[0] not in "123" or head[2] != "flux" or head[4] != vo:
                    continue
                ix = parts[1].split()
                lie = parts[2].split()
                rate = (ix[2] if len(ix) == 3 else "-") + "/" + (lie[2] if len(lie) == 3 else "n/a")
                rows.setdefault((head[0], head[1]), {})[head[3]] = rate
            for (n, k), r in rows.items():
                print(f"{grid:<14} {m:<9} {n:<2} {k:<2} {r.get('centered', ''):<13} {r.get('weno3', ''):<13} "
                      f"{r.get('weno5', ''):<13}")


if __name__ == "__main__":
    main()
