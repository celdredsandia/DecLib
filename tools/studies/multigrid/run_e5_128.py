from study_linear import *
print("E5 at N = 128, multiplicative patches only (GMRES iterations):")
P = lambda cx: sp.block_diag([prolongation(cx, 1), prolongation(cx, 2)]).tocsr()
for eps in (0.0, 0.5):
    for c in (1.0, 8.0, 64.0):
        out = []
        for name, sm in (("cell", lambda cx, A: PatchSmoother(A, cell_patches(cx, cx.n1), 1.0, 2)),
                         ("star", lambda cx, A: PatchSmoother(A, vertex_star_edges_faces(cx, cx.n1), 1.0, 2))):
            mg = build(grids(128, True), K(c, eps, 128), P, sm)
            b = rng.standard_normal(mg.levels[0]["A"].shape[0])
            out.append(f"{name} {mg.krylov(b, maxiter=60)[0]}")
        print(f"  eps = {eps:g}; c = {c:g}: " + ", ".join(out), flush=True)
