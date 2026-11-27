//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file subgrid_predict_q.cpp
//! \brief prediction of the subgrid energy flux Q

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
//! \fn TaskStatus Subgrid::PredictQ
//! \brief Stores the subgrid energy flux
//!   Q_i = v_j R_ij + q_i,   v = m / rho,
//! (sec:Q-decomp of the notes) in the active cells and 1 ghost layer, the cells
//! SubgridDivergence reads. v_j R_ij is the work of the subgrid stress, from u0 and
//! PredictR's R in the same cell (0 with model_r = zero); q is the Galilean-invariant
//! flux of models/conserved/Q_model.py:
//!   zero:    Q = 0 (and div Q is left out of the energy equation)
//!   neutral: q = 0, Q = v R
//!   ml:      the network of weights_q (z_m, a_x, a_y, a_z, from the 20 features of u0 and,
//!            for a 24-input model, ln k_max and grad ln k_max: FillQInputs,
//!            subgrid_inputs.hpp), q = rho k_max^{3/2} exp(z_m) a / |a| (sn::q_vector),
//!            rho and k_max = (E - m^2/2 rho)/rho of u0. q needs no other model.
//!   - block / periodic face: the 1 ghost layer is exact (the constructor checks
//!     ng >= 1 + stencil/2 + 1).
//!   - physical face: the ghost layer takes q of the adjacent active cell, as R does in
//!     PredictR. Behind a reflecting face the normal component of q changes sign, as a
//!     vector does under the reflection; behind any other face q is copied unchanged.
//!     v R is formed in the ghost cell itself, from its u0 (set by the boundary condition)
//!     and the R that PredictR stored there.

TaskStatus Subgrid::PredictQ(Driver *pdrive, int stage) {
  if (model_q.type == SubgridModelType::zero) {
    Kokkos::deep_copy(DevExeSpace(), qsg, 0.0);
    return TaskStatus::complete;
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int ng = indcs.ng;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool ml = (model_q.type == SubgridModelType::ml);
  const bool with_r = (model_r.type != SubgridModelType::zero);

  // (1) z_m, a of the q network on the active cells and 1 ghost layer
  const OutputBox box{ng - 1, ng - 1, ng - 1, nx3 + 2, nx2 + 2, nx1 + 2};
  sn::Vec out;
  size_t ncell = 0;
  if (ml) {
    SubgridNet &net = *model_q.net;
    FillQInputs(pmy_pack, net, box);
    EvaluateNet(net);
    out = net.out;  // after FillFeatureInputs, which (re)sizes it
    ncell = net.work.ncell;
  }

  // (2) q and Q = v R + q
  auto &u0 = pmy_pack->phydro->u0;
  auto &bcs = pmy_pack->pmb->mb_bcs.d_view;
  auto &rsg_ = rsg;
  auto &qsg_ = qsg;
  // the ghost layer along the axes the mesh has (ml models need a 3D mesh)
  const int g2 = pmy_pack->pmesh->multi_d ? 1 : 0;
  const int g3 = pmy_pack->pmesh->three_d ? 1 : 0;
  par_for("qsg", DevExeSpace(), 0, nmb-1, ks-g3, ke+g3, js-g2, je+g2, is-1, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real q[3] = {0.0, 0.0, 0.0};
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
      sn::Real z[4];
      for (int c = 0; c < 4; ++c) z[c] = out(c*ncell + cell);
      // rho and k_max of the source cell, whose features the network saw
      const Real rho = u0(m,IDN,kk,jj,ii);
      const Real m2 = SQR(u0(m,IM1,kk,jj,ii)) + SQR(u0(m,IM2,kk,jj,ii)) +
                      SQR(u0(m,IM3,kk,jj,ii));
      const Real k_max = (u0(m,IEN,kk,jj,ii) - 0.5*m2/rho)/rho;
      sn::q_vector(z, rho, k_max, q);
      // mirror behind reflecting faces: P q with P = diag(+-1), -1 on the normal
      if (BehindReflect(i, is, ie, f1i, f1o)) q[0] = -q[0];
      if (BehindReflect(j, js, je, f2i, f2o)) q[1] = -q[1];
      if (BehindReflect(k, ks, ke, f3i, f3o)) q[2] = -q[2];
    }
    if (with_r) {
      const Real rho = u0(m,IDN,k,j,i);
      const Real v1 = u0(m,IM1,k,j,i)/rho;
      const Real v2 = u0(m,IM2,k,j,i)/rho;
      const Real v3 = u0(m,IM3,k,j,i)/rho;
      q[0] += v1*rsg_(m,IRXX,k,j,i) + v2*rsg_(m,IRXY,k,j,i) + v3*rsg_(m,IRXZ,k,j,i);
      q[1] += v1*rsg_(m,IRXY,k,j,i) + v2*rsg_(m,IRYY,k,j,i) + v3*rsg_(m,IRYZ,k,j,i);
      q[2] += v1*rsg_(m,IRXZ,k,j,i) + v2*rsg_(m,IRYZ,k,j,i) + v3*rsg_(m,IRZZ,k,j,i);
    }
    qsg_(m,IVECX,k,j,i) = q[0];
    qsg_(m,IVECY,k,j,i) = q[1];
    qsg_(m,IVECZ,k,j,i) = q[2];
  });
  return TaskStatus::complete;
}

} // namespace subgrid
