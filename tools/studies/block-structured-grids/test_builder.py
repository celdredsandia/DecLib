import numpy as np, scipy.sparse as sp
from complexes import *
for cells, per in [((3,4),(False,False)),((3,4),(True,False)),((2,3,4),(False,False,False)),((2,3,4),(False,True,False)),((3,3,3),(True,True,True))]:
    b = Block(cells, periodic=per)
    ds = [b.d(k) for k in range(b.n)]
    dd = max(abs(ds[k+1]@ds[k]).max() for k in range(b.n-1))
    print(cells, per, "dd", dd, "betti", betti(ds, [b.size[k] for k in range(b.n+1)]))
    # traces commute with d up to the face block's sign convention
    for axis in range(b.n):
        if per[axis]: continue
        fb = b.face_block(axis)
        for k in range(b.n-1):
            lhs = b.trace(k+1, axis, 1) @ ds[k]
            rhs = fb.d(k) @ b.trace(k, axis, 1)
            ok = min(abs(lhs-rhs).max(), abs(lhs+rhs).max())
            assert ok == 0, (axis, k)
        # transfers commute on the face block and R P = I
        fbf = Block([2*c for c in fb.cells], periodic=fb.periodic)
        for k in range(fb.n+1):
            R = face_transfer(fb, k, 'R'); P = face_transfer(fb, k, 'P')
            assert abs(R@P - sp.identity(R.shape[0])).max() < 1e-14
            if k < fb.n:
                R1_ = face_transfer(fb, k+1, 'R'); P1_ = face_transfer(fb, k+1, 'P')
                assert abs(R1_@fbf.d(k) - fb.d(k)@R).max() < 1e-14
                assert abs(P1_@fb.d(k) - fbf.d(k)@P).max() < 1e-14
print("traces and transfers commute; R P = I")
n=8
print("cubic/parabolic pair commutes:", abs(P1_parabolic(n)@D1(n,True) - D1(2*n,True)@P0_cubic(n)).max(), " R1 P1p = I:", abs(R1(n,True)@P1_parabolic(n)-sp.identity(n)).max())
print("linear P0 with parabolic P1 commutes?:", abs(P1_parabolic(n)@D1(n,True) - D1(2*n,True)@P0(n,True)).max())
