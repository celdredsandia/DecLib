/* Prototype: the layout of an extruded DMStag built on a base DMStag with the
   public PETSc interface only.

   An extruded grid is a column of L layers over every element of a base
   DMStag of dimension m = 1, 2 or 3. Its points are tensor strata: a base
   stratum (vertex, edge, face, element of the base) times a level (q = 0) or
   a layer (q = 1). dof[p][q] values sit on every point whose base stratum
   has dimension p. Columns are never split between ranks, so the parallel
   layout is the base's.

   Local (ghosted) layout: the base's ghosted elements in DMStag order, the
   layer index innermost, all tensor strata of an (element, layer) together.
   Global layout: the same order restricted to the owned points that exist.

   The program builds the local-to-global map from one helper DMStag, makes
   the scatter, and checks it against a function of the global point.

   Options: -m <1|2|3> -n <cells per base axis> -layers <L> -bper <0|1 per base axis>
            -vper <0|1> -sw <base stencil width> -sv <ghost layers> -dof p0q0,p0q1,p1q0,... */
#include <petscdmstag.h>

typedef struct {
  DM             base, H;
  PetscInt       m, L, sv, sw;
  DMBoundaryType bv;
  PetscInt       dof[4][2];
  PetscInt       ns;         /* base strata that carry values */
  PetscInt       sdim[8];    /* dimension of base stratum s */
  PetscInt       sH[8];      /* slot of its first value in the helper */
  PetscInt       slot[8][2]; /* slot of (s, q) in a local extruded element */
  PetscInt       epe;        /* entries per local extruded element */
  PetscInt       nlev;       /* levels in the domain: L (periodic) or L + 1 */
  PetscInt       lg0, nlg;   /* first ghosted layer, number of ghosted layers */
  PetscInt       gx[3], gn[3], ox[3], on[3], oe[3], N[3];
  PetscInt       nlocal, nowned;
  PetscInt      *l2g;
} Ext;

static const DMStagStencilLocation locs[4][8] = {
  {DMSTAG_NULL_LOCATION},
  {DMSTAG_LEFT, DMSTAG_ELEMENT},
  {DMSTAG_DOWN_LEFT, DMSTAG_DOWN, DMSTAG_LEFT, DMSTAG_ELEMENT},
  {DMSTAG_BACK_DOWN_LEFT, DMSTAG_BACK_DOWN, DMSTAG_BACK_LEFT, DMSTAG_DOWN_LEFT, DMSTAG_BACK, DMSTAG_DOWN, DMSTAG_LEFT, DMSTAG_ELEMENT}
};
static const PetscInt ldim[4][8] = {{0}, {0, 1}, {0, 1, 1, 2}, {0, 1, 1, 1, 2, 2, 2, 3}};

/* Layer of the domain a ghosted layer index stands for, or -1 outside. */
static PetscInt WrapLayer(const Ext *ex, PetscInt l)
{
  if (ex->bv == DM_BOUNDARY_PERIODIC) return ((l % ex->L) + ex->L) % ex->L;
  return (l < 0 || l > ex->L) ? -1 : l;
}

static PetscErrorCode ExtSetUp(Ext *ex)
{
  PetscInt        G[4] = {0, 0, 0, 0}, epeH, nH, i, j, k, l, s, q, c, e;
  const PetscInt *lH;
  ISLocalToGlobalMapping map;

  PetscFunctionBegin;
  ex->nlev = ex->bv == DM_BOUNDARY_PERIODIC ? ex->L : ex->L + 1;
  for (PetscInt p = 0; p <= ex->m; ++p) G[p] = ex->nlev * ex->dof[p][0] + ex->L * ex->dof[p][1];
  PetscCall(DMStagCreateCompatibleDMStag(ex->base, G[0], G[1], G[2], G[3], &ex->H));
  PetscCall(DMSetUp(ex->H));
  PetscCall(DMStagGetEntriesPerElement(ex->H, &epeH));
  PetscCall(DMStagGetGhostCorners(ex->H, &ex->gx[0], &ex->gx[1], &ex->gx[2], &ex->gn[0], &ex->gn[1], &ex->gn[2]));
  PetscCall(DMStagGetCorners(ex->H, &ex->ox[0], &ex->ox[1], &ex->ox[2], &ex->on[0], &ex->on[1], &ex->on[2], &ex->oe[0], &ex->oe[1], &ex->oe[2]));
  PetscCall(DMStagGetGlobalSizes(ex->H, &ex->N[0], &ex->N[1], &ex->N[2]));
  for (PetscInt a = ex->m; a < 3; ++a) {
    ex->gx[a] = 0;
    ex->gn[a] = 1;
    ex->ox[a] = 0;
    ex->on[a] = 1;
    ex->oe[a] = 0;
    ex->N[a]  = 1;
  }
  /* Base strata with values, in the helper's (canonical) order: in 3D it is
     not the order by dimension (the edge along z comes after the xy face). */
  ex->ns  = 0;
  ex->epe = 0;
  for (s = 0; s < (1 << ex->m); ++s) {
    const PetscInt p = ldim[ex->m][s];
    PetscInt       h, t;
    if (!G[p]) continue;
    PetscCall(DMStagGetLocationSlot(ex->H, locs[ex->m][s], 0, &h));
    for (t = ex->ns; t > 0 && ex->sH[t - 1] > h; --t) {
      ex->sH[t]   = ex->sH[t - 1];
      ex->sdim[t] = ex->sdim[t - 1];
    }
    ex->sH[t]   = h;
    ex->sdim[t] = p;
    ++ex->ns;
  }
  for (s = 0; s < ex->ns; ++s) {
    ex->slot[s][0] = ex->epe;
    ex->epe += ex->dof[ex->sdim[s]][0];
    ex->slot[s][1] = ex->epe;
    ex->epe += ex->dof[ex->sdim[s]][1];
  }
  if (ex->bv == DM_BOUNDARY_NONE) ex->sv = 0;
  ex->lg0    = -ex->sv;
  ex->nlg    = ex->nlev + 2 * ex->sv;
  ex->nlocal = ex->gn[0] * ex->gn[1] * ex->gn[2] * ex->nlg * ex->epe;
  PetscCall(PetscMalloc1(ex->nlocal, &ex->l2g));
  PetscCall(DMGetLocalToGlobalMapping(ex->H, &map));
  PetscCall(ISLocalToGlobalMappingGetSize(map, &nH));
  PetscCheck(nH == ex->gn[0] * ex->gn[1] * ex->gn[2] * epeH, PETSC_COMM_SELF, PETSC_ERR_PLIB, "unexpected helper layout");
  PetscCall(ISLocalToGlobalMappingGetIndices(map, &lH));
  ex->nowned = 0;
  for (k = 0; k < ex->gn[2]; ++k)
    for (j = 0; j < ex->gn[1]; ++j)
      for (i = 0; i < ex->gn[0]; ++i) {
        PetscInt g0 = -1, E = 0, Etop = 0, off[8][2], offtop[8];
        PetscBool owned;
        const PetscInt ijk[3] = {i + ex->gx[0], j + ex->gx[1], k + ex->gx[2]};

        e = (k * ex->gn[1] + j) * ex->gn[0] + i;
        /* The strata of this element that exist, and where its values start. */
        for (s = 0; s < ex->ns; ++s) {
          const PetscInt h = lH[e * epeH + ex->sH[s]];
          off[s][0] = off[s][1] = offtop[s] = -1;
          if (h < 0) continue;
          if (g0 < 0) g0 = h;
          PetscCheck(h >= g0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "helper block out of order");
          off[s][0] = E;
          E += ex->dof[ex->sdim[s]][0];
          off[s][1] = E;
          E += ex->dof[ex->sdim[s]][1];
          offtop[s] = Etop;
          Etop += ex->dof[ex->sdim[s]][0];
        }
        owned = PETSC_TRUE;
        for (PetscInt a = 0; a < ex->m; ++a)
          if (ijk[a] < ex->ox[a] || ijk[a] >= ex->ox[a] + ex->on[a] + ex->oe[a]) owned = PETSC_FALSE;
        for (l = 0; l < ex->nlg; ++l) {
          const PetscInt lw = WrapLayer(ex, l + ex->lg0);
          for (s = 0; s < ex->ns; ++s)
            for (q = 0; q < 2; ++q)
              for (c = 0; c < ex->dof[ex->sdim[s]][q]; ++c) {
                PetscInt g = -1;
                if (lw >= 0 && off[s][q] >= 0) {
                  if (lw < ex->L) g = g0 + lw * E + off[s][q] + c;
                  else if (q == 0) g = g0 + ex->L * E + offtop[s] + c;
                }
                ex->l2g[(e * ex->nlg + l) * ex->epe + ex->slot[s][q] + c] = g;
                if (g >= 0 && owned && l + ex->lg0 >= 0 && l + ex->lg0 < ex->nlev) ++ex->nowned;
              }
        }
      }
  PetscCall(ISLocalToGlobalMappingRestoreIndices(map, &lH));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* A number that names the global point of a local entry. */
static PetscScalar PointValue(const Ext *ex, PetscInt e, PetscInt l, PetscInt s, PetscInt q, PetscInt c, const PetscBool bper[])
{
  PetscInt ijk[3], v = 0;
  ijk[0] = e % ex->gn[0] + ex->gx[0];
  ijk[1] = (e / ex->gn[0]) % ex->gn[1] + ex->gx[1];
  ijk[2] = e / (ex->gn[0] * ex->gn[1]) + ex->gx[2];
  for (PetscInt a = 0; a < 3; ++a) {
    if (a < ex->m && bper[a]) ijk[a] = ((ijk[a] % ex->N[a]) + ex->N[a]) % ex->N[a];
    v = v * 211 + ijk[a] + 7;
  }
  v = (((v * 67 + WrapLayer(ex, l)) * 8 + s) * 2 + q) * 5 + c;
  return (PetscScalar)v;
}

int main(int argc, char **argv)
{
  Ext         ex;
  MPI_Comm    comm;
  PetscInt    n = 6, nd, i, bad = 0, mapped = 0, rstart, rend, Nglobal, nexpect;
  PetscInt    dofs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  PetscInt    bperi[3] = {1, 1, 1};
  PetscBool   bper[3], vper = PETSC_FALSE, *seen;
  PetscMPIInt size;
  Vec         g, loc;
  IS          from, to;
  VecScatter  gtol;
  PetscInt   *ig, *il, nm = 0;
  PetscScalar *a;
  const PetscScalar *ar;
  PetscReal   sum, lsum;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  comm = PETSC_COMM_WORLD;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  ex.m  = 2;
  ex.L  = 5;
  ex.sv = 2;
  ex.sw = 2;
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &ex.m, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-layers", &ex.L, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-sv", &ex.sv, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-sw", &ex.sw, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-vper", &vper, NULL));
  nd = 3;
  PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-bper", bperi, &nd, NULL));
  nd = 8;
  PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-dof", dofs, &nd, NULL));
  for (i = 0; i < 3; ++i) bper[i] = bperi[i] ? PETSC_TRUE : PETSC_FALSE;
  for (i = 0; i < 4; ++i) {
    ex.dof[i][0] = i <= ex.m ? dofs[2 * i] : 0;
    ex.dof[i][1] = i <= ex.m ? dofs[2 * i + 1] : 0;
  }
  ex.bv = vper ? DM_BOUNDARY_PERIODIC : DM_BOUNDARY_GHOSTED;
#define BT(a) (bper[a] ? DM_BOUNDARY_PERIODIC : DM_BOUNDARY_GHOSTED)
  if (ex.m == 1) PetscCall(DMStagCreate1d(comm, BT(0), n, 1, 1, DMSTAG_STENCIL_BOX, ex.sw, NULL, &ex.base));
  else if (ex.m == 2) PetscCall(DMStagCreate2d(comm, BT(0), BT(1), n, n + 1, PETSC_DECIDE, PETSC_DECIDE, 1, 1, 1, DMSTAG_STENCIL_BOX, ex.sw, NULL, NULL, &ex.base));
  else PetscCall(DMStagCreate3d(comm, BT(0), BT(1), BT(2), n, n + 1, n + 2, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 1, 1, 1, 1, DMSTAG_STENCIL_BOX, ex.sw, NULL, NULL, NULL, &ex.base));
  PetscCall(DMSetUp(ex.base));
  PetscCall(ExtSetUp(&ex));

  /* The global vector has the helper's layout: same sizes, same ranges. */
  PetscCall(DMCreateGlobalVector(ex.H, &g));
  PetscCall(VecGetOwnershipRange(g, &rstart, &rend));
  PetscCall(VecGetSize(g, &Nglobal));
  PetscCheck(rend - rstart == ex.nowned, PETSC_COMM_SELF, PETSC_ERR_PLIB, "owned entries %" PetscInt_FMT " != helper's %" PetscInt_FMT, ex.nowned, rend - rstart);
  nexpect = 0; /* points of the product complex times their values */
  {
    PetscInt cnt[4] = {0, 0, 0, 0};
    for (PetscInt s = 0; s < (1 << ex.m); ++s) {
      PetscInt c = 1;
      for (PetscInt a = 0; a < ex.m; ++a) c *= ((s >> a) & 1) ? ex.N[a] : (bper[a] ? ex.N[a] : ex.N[a] + 1);
      cnt[__builtin_popcount((unsigned)s)] += c;
    }
    for (PetscInt p = 0; p <= ex.m; ++p) nexpect += cnt[p] * (ex.nlev * ex.dof[p][0] + ex.L * ex.dof[p][1]);
  }
  PetscCheck(nexpect == Nglobal, comm, PETSC_ERR_PLIB, "global size %" PetscInt_FMT " != count of the product complex %" PetscInt_FMT, Nglobal, nexpect);

  /* Owned entries are numbered once each and fill the rank's range. */
  PetscCall(PetscCalloc1(ex.nowned, &seen));
  PetscCall(VecGetArray(g, &a));
  for (i = 0; i < ex.nlocal; ++i) {
    const PetscInt gi = ex.l2g[i];
    if (gi < rstart || gi >= rend) continue;
    {
      const PetscInt el = i / ex.epe, sl = i % ex.epe, e = el / ex.nlg, l = el % ex.nlg + ex.lg0;
      PetscInt       s, q = 0, c = 0;
      for (s = 0; s < ex.ns; ++s) {
        if (sl >= ex.slot[s][0] && sl < ex.slot[s][0] + ex.dof[ex.sdim[s]][0]) {
          q = 0;
          c = sl - ex.slot[s][0];
          break;
        }
        if (sl >= ex.slot[s][1] && sl < ex.slot[s][1] + ex.dof[ex.sdim[s]][1]) {
          q = 1;
          c = sl - ex.slot[s][1];
          break;
        }
      }
      seen[gi - rstart] = PETSC_TRUE;
      a[gi - rstart]    = PointValue(&ex, e, l, s, q, c, bper);
    }
  }
  for (i = 0; i < ex.nowned; ++i) PetscCheck(seen[i], PETSC_COMM_SELF, PETSC_ERR_PLIB, "global entry %" PetscInt_FMT " not reached", i + rstart);
  PetscCall(VecRestoreArray(g, &a));
  PetscCall(PetscFree(seen));

  /* Scatter to the ghosted local vector and compare every mapped entry. */
  PetscCall(PetscMalloc2(ex.nlocal, &ig, ex.nlocal, &il));
  for (i = 0; i < ex.nlocal; ++i)
    if (ex.l2g[i] >= 0) {
      ig[nm] = ex.l2g[i];
      il[nm] = i;
      ++nm;
    }
  PetscCall(VecCreateSeq(PETSC_COMM_SELF, ex.nlocal, &loc));
  PetscCall(ISCreateGeneral(comm, nm, ig, PETSC_COPY_VALUES, &from));
  PetscCall(ISCreateGeneral(PETSC_COMM_SELF, nm, il, PETSC_COPY_VALUES, &to));
  PetscCall(VecScatterCreate(g, from, loc, to, &gtol));
  PetscCall(VecSet(loc, -1.0));
  PetscCall(VecScatterBegin(gtol, g, loc, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(gtol, g, loc, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecGetArrayRead(loc, &ar));
  for (i = 0; i < ex.nlocal; ++i) {
    const PetscInt el = i / ex.epe, sl = i % ex.epe, e = el / ex.nlg, l = el % ex.nlg + ex.lg0;
    PetscInt       s, q = 0, c = 0;
    if (ex.l2g[i] < 0) {
      if (PetscRealPart(ar[i]) != -1.0) ++bad;
      continue;
    }
    for (s = 0; s < ex.ns; ++s) {
      if (sl >= ex.slot[s][0] && sl < ex.slot[s][0] + ex.dof[ex.sdim[s]][0]) {
        q = 0;
        c = sl - ex.slot[s][0];
        break;
      }
      if (sl >= ex.slot[s][1] && sl < ex.slot[s][1] + ex.dof[ex.sdim[s]][1]) {
        q = 1;
        c = sl - ex.slot[s][1];
        break;
      }
    }
    ++mapped;
    if (ar[i] != PointValue(&ex, e, l, s, q, c, bper)) ++bad;
  }
  PetscCall(VecRestoreArrayRead(loc, &ar));
  /* The transpose: ones summed back count the copies of every point. */
  PetscCall(VecSet(g, 0.0));
  PetscCall(VecGetArray(loc, &a));
  for (i = 0; i < ex.nlocal; ++i) a[i] = ex.l2g[i] >= 0 ? 1.0 : 0.0;
  PetscCall(VecRestoreArray(loc, &a));
  PetscCall(VecScatterBegin(gtol, loc, g, ADD_VALUES, SCATTER_REVERSE));
  PetscCall(VecScatterEnd(gtol, loc, g, ADD_VALUES, SCATTER_REVERSE));
  PetscCall(VecSum(g, &sum));
  lsum = (PetscReal)mapped;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &lsum, 1, MPIU_REAL, MPIU_SUM, comm));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &bad, 1, MPIU_INT, MPI_SUM, comm));
  PetscCall(PetscPrintf(comm, "%" PetscInt_FMT "+1 D, %d ranks, base %s%s%s, column %s, %" PetscInt_FMT " layers, sw %" PetscInt_FMT ", sv %" PetscInt_FMT ": %" PetscInt_FMT " values, %s\n", ex.m, (int)size, bper[0] ? "p" : "w", ex.m > 1 ? (bper[1] ? "p" : "w") : "", ex.m > 2 ? (bper[2] ? "p" : "w") : "", vper ? "periodic" : "walls", ex.L, ex.sw, ex.sv, Nglobal, (!bad && sum == lsum) ? "ok" : "FAILED"));
  PetscCheck(!bad && sum == lsum, comm, PETSC_ERR_PLIB, "%" PetscInt_FMT " wrong local values", bad);
  PetscCall(VecScatterDestroy(&gtol));
  PetscCall(ISDestroy(&from));
  PetscCall(ISDestroy(&to));
  PetscCall(PetscFree2(ig, il));
  PetscCall(VecDestroy(&loc));
  PetscCall(VecDestroy(&g));
  PetscCall(PetscFree(ex.l2g));
  PetscCall(DMDestroy(&ex.H));
  PetscCall(DMDestroy(&ex.base));
  PetscCall(PetscFinalize());
  return 0;
}
