//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file subgrid_predict_r.cpp
//! \brief prediction of the subgrid momentum flux R

#include <cstddef>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "bvals/bvals.hpp"
#include "hydro/hydro.hpp"
#include "subgrid/subgrid.hpp"
#include "subgrid/subgrid_net.hpp"
#include "subgrid/subgrid_inputs.hpp"

namespace subgrid {

namespace {
// true in a ghost cell i behind a reflecting physical face along one axis
KOKKOS_INLINE_FUNCTION bool BehindReflect(int i, int is, int ie, BoundaryFlag inner,
                                          BoundaryFlag outer) {
  return (i < is && inner == BoundaryFlag::reflect) ||
         (i > ie && outer == BoundaryFlag::reflect);
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Subgrid::PredictR
//! \brief Predicts z1..z5 from u0 (model_r), builds the traceless symmetric
//!   A = sum_k z_k E^(k),   S = e^A / Tr e^A,   R = 2 rho k_sg S
//! (models/conserved/rvv_model.py, sn::shape_tensor) and stores R (rsg) and the
//! eigen-decomposition A = V diag(l) V^T (aeval = l, aevec(3a + b) = V[a][b], column b the
//! eigenvector of l[b]) in the active cells and 1 ghost layer, the cells
//! SubgridDivergence reads. rho is u0's and k_sg PredictKsg's, in the same cell.
//!   zero:    R = 0 (and aeval = aevec = 0)
//!   neutral: z1..z5 = 0, i.e. A = 0, S = I/3, R = (2/3) rho k_sg I
//!   ml:      the S network of weights_r (z1..z5, or z0..z5 with z0 unused), whose inputs
//!            are taken as PredictKsg's (subgrid_inputs.hpp):
//!   - block / periodic face: the 1 ghost layer is exact (the constructor checks
//!     ng >= 1 + stencil/2 + 1), so the result does not depend on the decomposition.
//!   - physical face: the ghost layer takes S of the adjacent active cell, as f is copied
//!     there by PredictKsg. Behind a reflecting face S is mirrored: the components with one
//!     index along the face normal change sign (S_xy, S_xz behind an x face), as R does
//!     under the reflection, and the rows of V along the normal with them; the eigenvalues
//!     are unchanged. Behind any other face S is copied unchanged.

TaskStatus Subgrid::PredictR(Driver *pdrive, int stage) {
  if (model_r.type == SubgridModelType::zero) {
    Kokkos::deep_copy(DevExeSpace(), rsg, 0.0);
    Kokkos::deep_copy(DevExeSpace(), aeval, 0.0);
    Kokkos::deep_copy(DevExeSpace(), aevec, 0.0);
    return TaskStatus::complete;
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int ng = indcs.ng;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool ml = (model_r.type == SubgridModelType::ml);

  // (1) z1..z5 of the S network on the active cells and 1 ghost layer
  const OutputBox box{ng - 1, ng - 1, ng - 1, nx3 + 2, nx2 + 2, nx1 + 2};
  sn::Vec out;
  int first = 0;
  size_t ncell = 0;
  if (ml) {
    SubgridNet &net = *model_r.net;
    FillFeatureInputs(pmy_pack, net, box);
    EvaluateNet(net);
    out = net.out;  // after FillFeatureInputs, which (re)sizes it
    first = net.model.n_out - 5;
    ncell = net.work.ncell;
  }

  // (2) S, the eigen-decomposition of A and R
  auto &u0 = pmy_pack->phydro->u0;
  auto &bcs = pmy_pack->pmb->mb_bcs.d_view;
  auto &ksg_ = ksg;
  auto &rsg_ = rsg;
  auto &aeval_ = aeval;
  auto &aevec_ = aevec;
  // the ghost layer along the axes the mesh has (ml models need a 3D mesh)
  const int g2 = pmy_pack->pmesh->multi_d ? 1 : 0;
  const int g3 = pmy_pack->pmesh->three_d ? 1 : 0;
  par_for("rsg", DevExeSpace(), 0, nmb-1, ks-g3, ke+g3, js-g2, je+g2, is-1, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    sn::Real z[5] = {0, 0, 0, 0, 0}, S[6], l[3], V[3][3];
    if (ml) {
      const BoundaryFlag f1i = bcs(m, BoundaryFace::inner_x1);
      const BoundaryFlag f1o = bcs(m, BoundaryFace::outer_x1);
      const BoundaryFlag f2i = bcs(m, BoundaryFace::inner_x2);
      const BoundaryFlag f2o = bcs(m, BoundaryFace::outer_x2);
      const BoundaryFlag f3i = bcs(m, BoundaryFace::inner_x3);
      const BoundaryFlag f3o = bcs(m, BoundaryFace::outer_x3);
      const int ii = GhostSource(i, is, ie, f1i, f1o);
      const int jj = GhostSource(j, js, je, f2i, f2o);
      const int kk = GhostSource(k, ks, ke, f3i, f3o);
      const size_t cell = box.Cell(m, kk, jj, ii);
      for (int c = 0; c < 5; ++c) z[c] = out((first + c)*ncell + cell);
      sn::shape_tensor(z, S, l, V);
      // mirror behind reflecting faces: P S P and P V with P = diag(+-1), -1 on the normal
      const bool flip[3] = {BehindReflect(i, is, ie, f1i, f1o),
                            BehindReflect(j, js, je, f2i, f2o),
                            BehindReflect(k, ks, ke, f3i, f3o)};
      const int pi[6] = {0, 1, 2, 0, 0, 1}, pj[6] = {0, 1, 2, 1, 2, 2};
      for (int c = 3; c < 6; ++c) {
        if (flip[pi[c]] != flip[pj[c]]) S[c] = -S[c];
      }
      for (int a = 0; a < 3; ++a) {
        if (flip[a]) {
          for (int b = 0; b < 3; ++b) V[a][b] = -V[a][b];
        }
      }
    } else {
      sn::shape_tensor(z, S, l, V);  // A = 0: S = I/3, l = 0, V = I
    }
    const Real r2k = 2.0*u0(m,IDN,k,j,i)*ksg_(m,k,j,i);
    rsg_(m,IRXX,k,j,i) = r2k*static_cast<Real>(S[0]);
    rsg_(m,IRYY,k,j,i) = r2k*static_cast<Real>(S[1]);
    rsg_(m,IRZZ,k,j,i) = r2k*static_cast<Real>(S[2]);
    rsg_(m,IRXY,k,j,i) = r2k*static_cast<Real>(S[3]);
    rsg_(m,IRXZ,k,j,i) = r2k*static_cast<Real>(S[4]);
    rsg_(m,IRYZ,k,j,i) = r2k*static_cast<Real>(S[5]);
    for (int a = 0; a < 3; ++a) {
      aeval_(m,a,k,j,i) = static_cast<Real>(l[a]);
      for (int b = 0; b < 3; ++b) aevec_(m,3*a+b,k,j,i) = static_cast<Real>(V[a][b]);
    }
  });
  return TaskStatus::complete;
}

} // namespace subgrid
