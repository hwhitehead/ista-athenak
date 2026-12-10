// this problem generator is designed to be used to study the shearing frame
// it inherits much of its structure from the cbdiso_3d.cpp pgen
// pgen is UNDER CONSTRUCTION and untested

#include <math.h>
#include <algorithm>
#include <iostream>
#include <cstddef>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <Kokkos_MathematicalFunctions.hpp>

#include "parameter_input.hpp"
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "coordinates/cell_locations.hpp"

#include "nbody/nbody.hpp"
#include "globals.hpp"

// prototypes for user-defined BC and sourcefunction
void ShearingBoxBCs(Mesh *pm);
void ShearingBoxSrcTerms(Mesh *pm, const Real bdt);

// nbody problem generator
void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  
  // determine .hst output settings
  bool hist_nbody = pin->GetOrAddBoolean("nbody", "hist_nbody", false);
  if (hist_nbody) {
    user_hist = true;
    user_hist_func = nbody::NBodyHistory; 
  }

  // determine AMR settings
  user_ref_func = nbody::NBodyTrackRefinementCondition;

  // determine boundary condition settings
  user_bcs_func = ShearingBoxBCs;

  // add additional forcing func
  user_srcs_func = ShearingBoxSrcTerms;

  // skip initialization if this is a restart
  if (restart) return;

  // load mesh properties
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is     = indcs.is; 
  int &js     = indcs.js; 
  int &ks     = indcs.ks; 
  const int is_wg   = indcs.is - indcs.ng;
  const int ie_wg   = indcs.ie + indcs.ng; 
  const int js_wg   = (pmy_mesh_->multi_d) ? indcs.js - indcs.ng: indcs.js;
  const int je_wg   = (pmy_mesh_->multi_d) ? indcs.je + indcs.ng: indcs.je;
  const int ks_wg   = (pmy_mesh_->three_d) ? indcs.ks - indcs.ng: indcs.ks;
  const int ke_wg   = (pmy_mesh_->three_d) ? indcs.ke + indcs.ng: indcs.ke;
  
  bool is_ideal    = (pin->GetOrAddString("hydro", "eos", "ideal") == "ideal");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto &size          = pmbp->pmb->mb_size;
  const bool three_d  = pmy_mesh_->three_d;
  auto &w0_           = pmbp->phydro->w0; 

  // load ambient properties
  const Real rho0    = pin->GetOrAddReal("problem", "rho0", 1.0);
  const Real rho0_bg_fac = pin->GetOrAddReal("problem", "rho0_bg_fac", 1e-6);
  const Real Omega0  = pin->GetOrAddReal("problem", "Omega0", 1.0);
  const Real cs_iso  = pin->GetOrAddReal("hydro", "iso_sound_speed", 1.0);
  const Real H0      = pin->GetOrAddReal("problem", "H0", cs_iso / Omega0);
  const Real q_shear = pin->GetOrAddReal("problem", "q_shear", 1.5);
  const Real inv_gm1 = 1.0 / (pmbp->phydro->peos->eos_data.gamma - 1.0);

  // set initial hydrodynamic state
  if (pmbp->phydro != nullptr) 
  {
    // (3) loop over cells
    par_for("pgen_sbox", 
            DevExeSpace(),               // CPU or GPU execution space
            0, (pmbp->nmb_thispack-1),   // Loop 1: m = mesh block index (0 to N-1)
            ks_wg, ke_wg,                      // Loop 2: k = z index
            js_wg, je_wg,                      // Loop 3: j = y index
            is_wg, ie_wg,                      // Loop 4: i = x index
    
    KOKKOS_LAMBDA(int m, int k, int j, int i) { 

      // update coordinates for MeshBlock m
      Real &x1min = size.d_view(m).x1min;                   // xmin
      Real &x1max = size.d_view(m).x1max;                   // xmax
      int nx1     = indcs.nx1;                              // nx
      Real x1v    = CellCenterX(i-is, nx1, x1min, x1max);   // x coordinate

      Real &x2min = size.d_view(m).x2min;                   // ymin
      Real &x2max = size.d_view(m).x2max;                   // ymax
      int nx2     = indcs.nx2;                              // ny
      Real x2v    = CellCenterX(j-js, nx2, x2min, x2max);   // y coordinate

      Real &x3min = size.d_view(m).x3min;                   // zmin
      Real &x3max = size.d_view(m).x3max;                   // zmax
      int nx3     = indcs.nx3;                              // nz
      Real x3v    = CellCenterX(k-ks, nx3, x3min, x3max);   // z coordinate

      // determine local hydro state
      // TODO: extend to 3D
      Real rho = rho0 * Kokkos::exp(-0.5 * SQR(x3v / H0));
      rho = Kokkos::max(rho, rho0 * rho0_bg_fac); // enforce floor at large z
      const Real vx  = 0.0;
      const Real vy  = - q_shear * Omega0 * x1v;
      const Real vz  = 0.0;
      const Real U   = SQR(cs_iso) * rho * inv_gm1;

      // ===== Set primitive variables =====
      w0_(m, IDN, k, j, i)               = rho;              
      w0_(m, IVX, k, j, i)               = vx;               
      w0_(m, IVY, k, j, i)               = vy;               
      if (three_d)  w0_(m, IVZ, k, j, i) = vz;             
      if (is_ideal) w0_(m, IEN, k, j, i) = U;  
    }); // end parfor

    // ===== Convert primitives to conserved variables =====
    pmbp->phydro->peos->PrimToCons(w0_, pmbp->phydro->u0, is_wg, ie_wg, js_wg, je_wg, ks_wg, ke_wg);
  } // end hydro init 
  std::cout << "Completed ProblemGenerator::UserProblem on rank " << global_variable::my_rank << std::endl;
} // end ProblemGenerator

void ShearingBoxBCs(Mesh *pm) {
  
  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;
  int nmb = pm->pmb_pack->nmb_thispack;
  auto &size = pm->pmb_pack->pmb->mb_size;

  auto *phydro = pm->pmb_pack->phydro;
  if (phydro == nullptr) return;
  int nvar = phydro->nhydro + phydro->nscalars;
  auto &u0 = phydro->u0;

  // load sbox data
  const Real rho0 = pm->pmb_pack->pnbody->rho0;
  const Real Omega0 = pm->pmb_pack->pnbody->Omega0;
  const Real q_shear = pm->pmb_pack->pnbody->q_shear;
  const Real cs_sqr = SQR(pm->pmb_pack->pnbody->cs_iso);
  const Real H0 = pm->pmb_pack->pnbody->H0;
  const Real rho0_bg_fac = pm->pmb_pack->pnbody->rho0_bg_fac;
  const Real gamma = phydro->peos->eos_data.gamma;
  const Real e_fac = cs_sqr / (gamma - 1.0);
  const bool is_ideal = phydro->peos->eos_data.is_ideal;

  // X1 boundaries: always outflow
  par_for("sbox_x1", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),0,(ng-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {

    // inner X1
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
      for (int n = 0; n < nvar; ++n) {
        u0(m,n,k,j,i) = u0(m,n,k,j,is);
      } // end var loop
    } // end inner X1

    // outer X1
    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
      int ig = ie + i + 1; // location of outer X1 ghost indexed by i
      for (int n = 0; n < nvar; ++n) {
        u0(m,n,k,j,ig) = u0(m,n,k,j,ie);
      } // end var loop
    } // end outer X1
  });
  if (pm->one_d) return;

  // X2 boundaries: outflow OR refill (downstream vs upstream)
  par_for("sbox_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(ng-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    // inner X2
    if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
      if (x1v > 0) { // lower, outer X2 = outflow
        for (int n = 0; n < nvar; ++n) {
          u0(m,n,k,j,i) = u0(m,n,k,js,i);
        } // end var loop
      } else { // lower, inner X2 = refill ambient state
        Real rho = rho0 * Kokkos::exp(-0.5 * SQR(x3v / H0));
        rho = Kokkos::max(rho, rho0 * rho0_bg_fac); // enforce floor at large z        
        u0(m,IDN,k,j,i) = rho;
        u0(m,IM1,k,j,i) = 0.0;
        u0(m,IM2,k,j,i) = - rho0 * q_shear * Omega0 * x1v;
        u0(m,IM3,k,j,i) = 0.0;
        if (is_ideal) u0(m,IEN,k,j,i) = e_fac * rho0;
      } // region check
    } // end inner X2

    // outer X2
    if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
      int jg = je + j + 1; // location of outer X2 ghost indexed by j
      if (x1v > 0) { // upper, outer X2 = refill ambient state
        Real rho = rho0 * Kokkos::exp(-0.5 * SQR(x3v / H0));
        rho = Kokkos::max(rho, rho0 * rho0_bg_fac); // enforce floor at large z   
        u0(m,IDN,k,jg,i) = rho;
        u0(m,IM1,k,jg,i) = 0.0;
        u0(m,IM2,k,jg,i) = - rho0 * q_shear * Omega0 * x1v;
        u0(m,IM3,k,jg,i) = 0.0;
        if (is_ideal) u0(m,IEN,k,jg,i) = e_fac * rho0;
      } else { // upper, inner X2 = outflow
        for (int n = 0; n < nvar; ++n) {
          u0(m,n,k,jg,i) = u0(m,n,k,je,i);
        } // end var loop
      } // end region check
    } // end outer X2
  });
  if (pm->two_d) return;

  // X3 boundaries: always outflow
  par_for("sbox_x3", DevExeSpace(),0,(nmb-1),0,(ng-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {

    // inner X3
    if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
      for (int n = 0; n < nvar; ++n) {
        u0(m,n,k,j,i) = u0(m,n,ks,j,i);
      } // end var loop
    } // end inner X3

    // outer X3
    if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
      int kg = ke + k + 1; // location of outer X3 ghost indexed by k
      for (int n = 0; n < nvar; ++n) {
        u0(m,n,kg,j,i) = u0(m,n,ke,j,i);
      } // end var loop
    } // end outer X3
  });
  return;
}

void ShearingBoxSrcTerms(Mesh *pm, const Real bdt) {
  
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;

  // load sbox data
  if (pm->pmb_pack->pnbody == nullptr) return;
  Real Omega0 = pm->pmb_pack->pnbody->Omega0;
  Real q_shear = pm->pmb_pack->pnbody->q_shear;

  auto &prim = pmbp->phydro->w0;
  auto &cons = pmbp->phydro->u0;
  bool is_ideal = pmbp->phydro->peos->eos_data.is_ideal;
  par_for("sbox_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x = CellCenterX(i - is, indcs.nx1, x1min, x1max);
    Real z = CellCenterX(k - ks, indcs.nx3, x3min, x3max);

    // compute frame forces
    const Real ax = 2.0 * Omega0 * (q_shear * Omega0 * x + prim(m, IVY, k, j, i));
    const Real ay = - 2.0 * Omega0 * prim(m, IVX, k, j, i);
    const Real az = - SQR(Omega0) * z;

    // update conserved variables
    const Real rho_bdt = bdt * prim(m, IDN, k, j, i);
    cons(m, IM1, k, j, i) += ax * rho_bdt;
    cons(m, IM2, k, j, i) += ay * rho_bdt;
    cons(m, IM3, k, j, i) += az * rho_bdt;
    if (is_ideal) {
      cons(m, IEN, k, j, i) += (ax * prim(m, IVX, k, j, i)
                              + ay * prim(m, IVY, k, j, i)
                              + az * prim(m, IVZ, k, j, i)) * bdt;
    }
  });
}