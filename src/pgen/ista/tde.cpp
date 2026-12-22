// this problem generator is designed to be used to study the minidisc TDE problem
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
#include <Kokkos_Random.hpp>

#include "parameter_input.hpp"
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "coordinates/cell_locations.hpp"
#include "particles/particles.hpp"

#include "nbody/nbody.hpp"
#include "globals.hpp"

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

  // skip initialization if this is a restart
  if (restart) return;

  // 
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
  
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto &size          = pmbp->pmb->mb_size;
  const bool three_d  = pmy_mesh_->three_d;

  // load minidisc properties
  const int prograde    = pin->GetOrAddBoolean("problem", "prograde", true);
  const Real r_minidisc = pin->GetOrAddReal("problem", "r_minidisc", 0.25);
  const Real r_cavity   = pin->GetOrAddReal("problem", "r_cavity", 0.05);
  const Real rho0       = pin->GetOrAddReal("problem", "rho0", 1.0);
  
  // thermodynamic properties
  bool is_ideal    = (pin->GetOrAddString("hydro", "eos", "ideal") == "ideal");
  const Real Mach  = pin->GetOrAddReal("nbody", "Mach", 10.0);
  const Real alpha = pin->GetOrAddReal("nbody", "alpha", 0.0);

  // package body properties
  int num_nbody = pin->GetOrAddInteger("nbody", "num_nbody", 0);
  DualArray2D<Real> pgen_nbody_data;
  int pgen_nvar_data = 11; // number of variables in pgen_nbody_data register
  Kokkos::realloc(pgen_nbody_data, num_nbody, pgen_nvar_data); // NBodyDataIndices
  for (int n = 0; n < num_nbody; n++) {
    std::string str_n = std::to_string(n);
    // standard register imports, as in NBody
    pgen_nbody_data.h_view(n, 0) = pin->GetReal("nbody", "m" + str_n);
    pgen_nbody_data.h_view(n, 1) = pin->GetReal("nbody", "x" + str_n);
    pgen_nbody_data.h_view(n, 2) = pin->GetReal("nbody", "y" + str_n);
    pgen_nbody_data.h_view(n, 3) = pin->GetReal("nbody", "z" + str_n);
    pgen_nbody_data.h_view(n, 4) = pin->GetReal("nbody", "vx" + str_n);
    pgen_nbody_data.h_view(n, 5) = pin->GetReal("nbody", "vy" + str_n);
    pgen_nbody_data.h_view(n, 6) = pin->GetReal("nbody", "vz" + str_n);
    pgen_nbody_data.h_view(n, 7) = pin->GetReal("nbody", "r_soft" + str_n);
    // initial conditions imports
    pgen_nbody_data.h_view(n, 8) = pin->GetReal("nbody", "grade" + str_n);
    pgen_nbody_data.h_view(n, 9) = pin->GetReal("nbody", "r_cav" + str_n);
    pgen_nbody_data.h_view(n, 10) = pin->GetReal("nbody", "r_disk" + str_n);
  } // end nbody loop

  // push properties to device
  pgen_nbody_data.template modify<HostMemSpace>();
  pgen_nbody_data.template sync<DevExeSpace>();

  // determine build mode (single or double minidiscs)
  int host_index = -1; // initially, no host identified
  for (int n = 0; n < num_nbody; n++) {
    if (pgen_nbody_data.h_view(n, 10) > 0.0) {
      if (host_index == -1) {
        host_index = n; // first valid host identified
      } else {
        host_index = -2; // multiple hosts identified, build multiple minidiscs
      }
    }
  } // end nbody loop

  // unpack data pre par_for dispatch
  auto &w0_                = pmbp->phydro->w0; 
  const Real inv_Mach      = 1.0 / Mach;
  const Real inv_Mach_sqr  = SQR(inv_Mach);
  const Real inv_gm1       = 1.0 / (pmbp->phydro->peos->eos_data.gamma - 1.0);
  const Real cs_sqr_iso    = pin->GetOrAddReal("hydro", "iso_sound_speed", 1.0);
  const Real rho_floor_fac = pin->GetOrAddReal("problem", "rho_floor_fac", 1e-8);
  const Real rho_slope     = pin->GetOrAddReal("problem", "rho_slope", 0.0); // TODO: allow non-zero support
  const Real cs_sqr_floor  = pin->GetOrAddReal("problem", "cs_sqr_floor", 1e-8);
  const Real G_const       = pin->GetOrAddReal("nbody", "G_const", 1.0);
  const int soft_mode      = pin->GetOrAddInteger("nbody", "soft_mode", 0); 

  bool use_old_IC = false;

  // set initial hydrodynamic state
  if (pmbp->phydro != nullptr) 
  {
    // loop over all cells in MeshBlockPack and set ICs
    par_for("pgen_tde", 
            DevExeSpace(),                     // CPU or GPU execution space
            0, (pmbp->nmb_thispack-1),         // Loop 1: m = mesh block index (0 to N-1)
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

      // construct IC by build configuration
      if (host_index == -2) {
        // build multiple minidiscs

        // iterate over potential hosts, determine contributions
        // density: linear sum of minidisc contributions (assuming no overlap)
        // velocity: weighted by local angular frequency
        // sound speed: determine by constant Mach profile
        Real sum_rho         = 0.0;
        Real sum_phi         = 0.0;
        Real sum_omega_sqr   = 0.0;
        Real weighted_vx_sum = 0.0; 
        Real weighted_vy_sum = 0.0; 
        Real weighted_vz_sum = 0.0;
        for (int n = 0; n < num_nbody; n++) {
          // unpack host properties
          const Real m_host      = pgen_nbody_data.d_view(n, 0);
          const Real x_host      = pgen_nbody_data.d_view(n, 1);
          const Real y_host      = pgen_nbody_data.d_view(n, 2);
          const Real z_host      = pgen_nbody_data.d_view(n, 3);
          const Real vx_host     = pgen_nbody_data.d_view(n, 4);
          const Real vy_host     = pgen_nbody_data.d_view(n, 5);
          const Real vz_host     = pgen_nbody_data.d_view(n, 6);
          const Real r_soft_host = pgen_nbody_data.d_view(n, 7);
          const Real grade_host  = pgen_nbody_data.d_view(n, 8);
          const Real r_cav_host  = pgen_nbody_data.d_view(n, 9);
          const Real r_disk_host = pgen_nbody_data.d_view(n, 10);
          const Real r_b_host    = r_disk_host * 0.05; // TODO: add to athinput?

          // if host has no minidisc, skip to next body
          if (r_disk_host <= 0.0) continue;

          // determine distance to host
          const Real R_sqr = SQR(x1v - x_host) + SQR(x2v - y_host);
          const Real z = x3v - z_host;
          const Real R = Kokkos::sqrt(R_sqr);

          // set density using radial and vertical profile
          // disc is ALWAYS in the x-y plane, orbit is rotated
          // enforce radial HSE
          const Real exp_chi = Kokkos::exp((R - r_disk_host) / r_b_host);
          const Real window_fac = 1.0 / (1 + exp_chi) + rho_floor_fac; // smoothed top-hat truncation with floor
          // const Real power_fac  = Kokkos::pow(r_soft_host, rho_slope); // power law in radius
          // const Real cavity_fac = Kokkos::exp(-Kokkos::pow((r_cav_host / R), 4.0));
          // const Real vert_fac   = Kokkos::exp(-0.5 * SQR(z) / H_sqr); // unity if 2D
          // const Real rho        = rho0 * (window_fac * power_fac * vert_fac + rho_floor_fac);
          const Real rho = rho0 * window_fac;

          // compute logarithmic differentials in density and potential
          Real phi_soft, dphi_dr_soft;
          if (soft_mode == 0) {
            phi_soft = nbody::CalcPlummerPotential(G_const * m_host, R, r_soft_host);
            dphi_dr_soft = -nbody::CalcPlummerAcceleration(G_const * m_host, R, r_soft_host);
          } else {
            phi_soft = nbody::CalcSplinePotential(G_const * m_host, R, r_soft_host);
            dphi_dr_soft = -nbody::CalcSplineAcceleration(G_const * m_host, R, r_soft_host);
          }
          const Real drho_dr = - rho / r_b_host * exp_chi / ((1 + exp_chi) * (1 + rho_floor_fac * (1 + exp_chi)));
          const Real dlnrho_dr = drho_dr / rho;
          const Real dlnphi_dr = dphi_dr_soft / phi_soft; // formally dln|phi|_dr

          // set velocity to ensure radial hydrostatic equilibrium
          const Real v_k = Kokkos::sqrt(dphi_dr_soft * R);
          Real v_phi = v_k * Kokkos::sqrt(1 - inv_Mach_sqr * (1 + dlnrho_dr / dlnphi_dr));
          if (grade_host != 1.0) { // if retrograde, flip sign of velocity
            v_phi *= -1.0;
          }
          const Real phi = Kokkos::atan2(x2v - y_host, x1v - x_host); // RH argument from +x axis
          const Real vx = vx_host - v_phi * Kokkos::sin(phi);
          const Real vy = vy_host + v_phi * Kokkos::cos(phi);
          const Real vz = vz_host;

          // compute local orbital frequnecy
          const Real omega_sqr = G_const * pgen_nbody_data.d_view(n, 0) * Kokkos::pow(R, -3.0);
          
          // add local values to sum
          sum_omega_sqr   += omega_sqr;       // used to determine weighting
          sum_rho         += rho;             // linear sum (assume no minidisc overlap)
          weighted_vx_sum += vx * omega_sqr;  // weighted by square orbital frequency
          weighted_vy_sum += vy * omega_sqr;
          weighted_vz_sum += vz * omega_sqr;
          sum_phi         += phi_soft;        // coherant with constant Mach number profile
        } // end nbody loop

        // compute local hydrodynamic properties (applying normalisation and floors)
        const Real rho  = Kokkos::max(sum_rho, rho0 * rho_floor_fac);
        const Real norm = 1.0 / sum_omega_sqr;
        const Real vx   = weighted_vx_sum * norm;
        const Real vy   = weighted_vy_sum * norm;
        const Real vz   = weighted_vz_sum * norm;
        Real cs_sqr     = -sum_phi * inv_Mach_sqr;
        cs_sqr          = Kokkos::max(cs_sqr, cs_sqr_floor);
        const Real U    = cs_sqr * rho * inv_gm1;

        // stash primitive values
        w0_(m, IDN, k, j, i)               = rho;              
        w0_(m, IVX, k, j, i)               = vx;               
        w0_(m, IVY, k, j, i)               = vy;               
        if (three_d) w0_(m, IVZ, k, j, i)  = vz;             
        if (is_ideal) w0_(m, IEN, k, j, i) = U;   
      } else {
        // build single minidisc about body indexed by host_index

        // unpack host properties
        const Real m_host      = pgen_nbody_data.d_view(host_index, 0);
        const Real x_host      = pgen_nbody_data.d_view(host_index, 1);
        const Real y_host      = pgen_nbody_data.d_view(host_index, 2);
        const Real z_host      = pgen_nbody_data.d_view(host_index, 3);
        const Real vx_host     = pgen_nbody_data.d_view(host_index, 4);
        const Real vy_host     = pgen_nbody_data.d_view(host_index, 5);
        const Real vz_host     = pgen_nbody_data.d_view(host_index, 6);
        const Real r_soft_host = pgen_nbody_data.d_view(host_index, 7);
        const Real grade_host  = pgen_nbody_data.d_view(host_index, 8);
        const Real r_cav_host  = pgen_nbody_data.d_view(host_index, 9);
        const Real r_disk_host = pgen_nbody_data.d_view(host_index, 10);

        // determine distance to host
        const Real R_sqr = SQR(x1v - x_host) + SQR(x2v - y_host);
        const Real z = x3v - z_host;
        const Real R = Kokkos::sqrt(R_sqr);

        if (use_old_IC) {
          // set density using radial and vertical profile
          // disc is ALWAYS in the x-y plane, orbit is rotated
          const Real outer_profile = 1.0 / Kokkos::cosh(Kokkos::pow(R/r_disk_host,4.0));
          Real radial_profile;
          if (alpha == 0.0) {
            // constant nu -> constant surface density
            radial_profile = 1.0;
          } else {
            // constant alpha -> surface density propto r^-0.5
            if (R < r_soft_host) { // set as flat within sink
              radial_profile = Kokkos::pow(r_soft_host / r_disk_host, -0.5);
            } else {
              radial_profile = Kokkos::pow(R / r_disk_host, -0.5);
            }
          }
          const Real inner_profile = rho_floor_fac + (1.0 - rho_floor_fac) * Kokkos::exp(-Kokkos::pow((r_cav_host / R), 4.0));
          const Real H_sqr = R_sqr * inv_Mach_sqr;
          const Real vertical_profile = Kokkos::exp(-0.5 * SQR(z) / H_sqr); // unity if 2D
          Real rho = rho0 * radial_profile * inner_profile * outer_profile * vertical_profile;
          rho = Kokkos::max(rho, rho0 * rho_floor_fac);

          // set velocity in disc (everything softened-Keplerian about host)
          // velocity profile is such that g + v^2 / r + dPdr / rho = 0
          Real g_soft;
          if (soft_mode == 0) {
            g_soft = nbody::CalcPlummerAcceleration(G_const * m_host, R, r_soft_host);
          } else {
            g_soft = nbody::CalcSplineAcceleration(G_const * m_host, R, r_soft_host);
          }
          Real v_phi = Kokkos::sqrt(-g_soft * R * (1.0 - inv_Mach_sqr));
          if (grade_host != 1.0) { // if retrograde, flip sign of velocity
            v_phi *= -1.0;
          }
          const Real phi = Kokkos::atan2(x2v - y_host, x1v - x_host); // RH argument from +x axis
          const Real vx = vx_host - v_phi * Kokkos::sin(phi);
          const Real vy = vy_host + v_phi * Kokkos::cos(phi);
          const Real vz = vz_host;

          // set pressure using fixed Mach number prescription
          Real phi_grav;
          if (soft_mode == 0) {
            phi_grav = nbody::CalcPlummerPotential(G_const * m_host, R, r_soft_host);
          } else {
            phi_grav = nbody::CalcSplinePotential(G_const * m_host, R, r_soft_host);
          }
          Real cs_sqr_local = -phi_grav * inv_Mach_sqr;
          cs_sqr_local      = Kokkos::max(cs_sqr_local, cs_sqr_floor);
          const Real U      = cs_sqr_local * rho * inv_gm1;

          // ===== Set primitive variables =====
          w0_(m, IDN, k, j, i)               = rho;              
          w0_(m, IVX, k, j, i)               = vx;               
          w0_(m, IVY, k, j, i)               = vy;               
          if (three_d) w0_(m, IVZ, k, j, i)  = vz;             
          if (is_ideal) w0_(m, IEN, k, j, i) = U; 

        } else {
          // use HSE formatting for outer edge
          
          // compute window function W and radial gradient dW_dr
          const Real r_b_host = r_disk_host * 0.1; // TODO: make athinput option
          const Real dW_dr_min = -1.0 / (4 * r_b_host);
          const Real chi = (R - r_disk_host) / r_b_host;
          const Real exp_chi = Kokkos::exp(chi);
          const Real W = 1.0 / (1 + exp_chi);
          Real dW_dr = -(1.0/r_b_host) * exp_chi * W / (1 + exp_chi);
          dW_dr = Kokkos::max(dW_dr, dW_dr_min);

          // compute power-law function D and radial gradient dD_dr
          const Real D = Kokkos::pow(SQR(R) + SQR(r_soft_host), 0.5 * rho_slope);
          const Real dD_dr = -rho_slope * R * D / (SQR(R) + SQR(r_soft_host));

          // compute potential phi and gradient in potential dphi_dr
          Real phi, dphi_dr;
          if (soft_mode == 0) {
            phi     = nbody::CalcPlummerPotential(G_const * m_host, R, r_soft_host);
            dphi_dr = -nbody::CalcPlummerAcceleration(G_const * m_host, R, r_soft_host);
          } else {
            phi     = nbody::CalcSplinePotential(G_const * m_host, R, r_soft_host);
            dphi_dr = -nbody::CalcSplineAcceleration(G_const * m_host, R, r_soft_host);
          }

          // compute density and orbital velocity
          const Real rho     = rho0 * (D * W + rho_floor_fac);
          const Real drho_dr = (W * dD_dr + D * dW_dr); 
          // const Real log_fac_numer = drho_dr * phi + FLT_MIN;
          // const Real log_fac_denom = rho * dphi_dr + FLT_MIN;
          // const Real log_fac = log_fac_numer / log_fac_denom;

          Real log_fac = (drho_dr * phi) / (rho * dphi_dr); // WIP: INF values at init
          if (D * W < rho_floor_fac) {
            log_fac = 0.0;
          }
          
          // if (Kokkos::abs(log_fac) > 20) {
          //   Kokkos::printf("log_fac = %f, phi = %f, dphi_dr = %f, rho = %f, drho_dr = %f\n", 
          //                   log_fac, phi, dphi_dr, rho, drho_dr);
          //   Kokkos::printf("W = %f, dD_dr = %f, D = %f, dW_dr = %f\n",
          //                   W, dD_dr, D, dW_dr);
          //   log_fac = 0.0;
          // }
          const Real v_k     = Kokkos::sqrt(dphi_dr * R);
          //Real v_orb = v_k;
          Real v_orb         = v_k * Kokkos::sqrt(1 - inv_Mach_sqr * (1 + log_fac));
          if (grade_host != 1.0) { // if retrograde, flip sign of velocity
            v_orb *= -1.0;
          }

          // project velocity into host frame
          const Real arg = Kokkos::atan2(x2v - y_host, x1v - x_host); // RH argument from +x axis
          const Real vx = vx_host - v_orb * Kokkos::sin(arg);
          const Real vy = vy_host + v_orb * Kokkos::cos(arg);
          const Real vz = vz_host;

          // compute local temperature via potential
          Real cs_sqr_local = -phi * inv_Mach_sqr;
          cs_sqr_local      = Kokkos::max(cs_sqr_local, cs_sqr_floor);
          const Real U      = cs_sqr_local * rho * inv_gm1;

          // ===== Set primitive variables =====
          w0_(m, IDN, k, j, i)               = rho;              
          w0_(m, IVX, k, j, i)               = vx;               
          w0_(m, IVY, k, j, i)               = vy;               
          if (three_d) w0_(m, IVZ, k, j, i)  = vz;             
          if (is_ideal) w0_(m, IEN, k, j, i) = U; 
        }
      } // end single minidisc build
    }); // end parfor

    // ===== Convert primitives to conserved variables =====
    pmbp->phydro->peos->PrimToCons(w0_, pmbp->phydro->u0, is_wg, ie_wg, js_wg, je_wg, ks_wg, ke_wg);
  } // end hydro init 

  // determine particle build
  // currently only balanced for single MeshBlockPack deployment and single disc
  bool build_particles = (pin->GetOrAddReal("particles", "ppc", 0) > 0);
  if (build_particles) {
    std::cout << "Constructing particles in ProblemGenerator::UserProblem on rank " << global_variable::my_rank << std::endl;
    // unpack particle properties
    auto &mbsize = pmbp->pmb->mb_size;
    auto &pr = pmbp->ppart->prtcl_rdata;
    auto &pi = pmbp->ppart->prtcl_idata;
    auto &npart = pmbp->ppart->nprtcl_thispack;
    auto gids = pmbp->gids;
    auto gide = pmbp->gide;
    int nmb_thispack = pmbp->nmb_thispack;

    // initialize particles
    Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
    par_for("part_update",DevExeSpace(),0,(npart-1),
    KOKKOS_LAMBDA(const int p) {
      auto rand_gen = rand_pool64.get_state();  // get random number state this thread
      // choose parent MeshBlock randomly
      int m = static_cast<int>(rand_gen.frand()*(gide - gids + 1.0));
      pi(PGID,p) = gids + m;

      Real rand = rand_gen.frand();
      pr(IPX,p) = (1. - rand)*mbsize.d_view(m).x1min + rand*mbsize.d_view(m).x1max;
      pr(IPX,p) = fmin(pr(IPX,p),mbsize.d_view(m).x1max);
      pr(IPX,p) = fmax(pr(IPX,p),mbsize.d_view(m).x1min);

      rand = rand_gen.frand();
      pr(IPY,p) = (1. - rand)*mbsize.d_view(m).x2min + rand*mbsize.d_view(m).x2max;
      pr(IPY,p) = fmin(pr(IPY,p),mbsize.d_view(m).x2max);
      pr(IPY,p) = fmax(pr(IPY,p),mbsize.d_view(m).x2min);

      rand = rand_gen.frand();
      pr(IPZ,p) = (1. - rand)*mbsize.d_view(m).x3min + rand*mbsize.d_view(m).x3max;
      pr(IPZ,p) = fmin(pr(IPZ,p),mbsize.d_view(m).x3max);
      pr(IPZ,p) = fmax(pr(IPZ,p),mbsize.d_view(m).x3min);

      pr(IPVX,p) = 2.0*(rand_gen.frand() - 0.5);
      pr(IPVY,p) = 2.0*(rand_gen.frand() - 0.5);
      pr(IPVZ,p) = 2.0*(rand_gen.frand() - 0.5);

      rand_pool64.free_state(rand_gen);  // free state for use by other threads
    });

    /*
    // generate random state
    Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
    // randomly distribute particles in disc across host
    par_for("pgen_tde_part",DevExeSpace(),0,(npart-1),
    KOKKOS_LAMBDA(const int p) {
      // unpack host properties
      const Real m_host      = pgen_nbody_data.d_view(host_index, 0);
      const Real x_host      = pgen_nbody_data.d_view(host_index, 1);
      const Real y_host      = pgen_nbody_data.d_view(host_index, 2);
      const Real z_host      = pgen_nbody_data.d_view(host_index, 3);
      const Real vx_host     = pgen_nbody_data.d_view(host_index, 4);
      const Real vy_host     = pgen_nbody_data.d_view(host_index, 5);
      const Real vz_host     = pgen_nbody_data.d_view(host_index, 6);
      const Real r_soft_host = pgen_nbody_data.d_view(host_index, 7);
      const Real grade_host  = pgen_nbody_data.d_view(host_index, 8);
      const Real r_cav_host  = pgen_nbody_data.d_view(host_index, 9);
      const Real r_disk_host = pgen_nbody_data.d_view(host_index, 10);

      // select random radius and angle in disc
      auto rand_gen = rand_pool64.get_state();  // get random number state this thread
      Real R_rand = Kokkos::sqrt(rand_gen.frand() * r_disk_host);
      Real phi_rand = rand_gen.frand() * 2.0 * M_PI;

      // set velocity in disc (everything softened-Keplerian about host)
      // velocity profile is such that g + v^2 / r + dPdr / rho = 0
      Real g_soft;
      if (soft_mode == 0) {
        g_soft = nbody::CalcPlummerAcceleration(G_const * m_host, R_rand, r_soft_host);
      } else {
        g_soft = nbody::CalcSplineAcceleration(G_const * m_host, R_rand, r_soft_host);
      }
      Real v_phi = Kokkos::sqrt(-g_soft * R_rand * (1.0 - inv_Mach_sqr));
      if (grade_host != 1.0) { // if retrograde, flip sign of velocity
        v_phi *= -1.0;
      }
      
      // set particle position and velocity
      pr(IPX,p)  = x_host + R_rand * Kokkos::cos(phi_rand);
      pr(IPY,p)  = y_host + R_rand * Kokkos::sin(phi_rand);
      pr(IPZ,p)  = z_host;
      pr(IPVX,p) = vx_host - v_phi * Kokkos::sin(phi_rand);
      pr(IPVY,p) = vy_host + v_phi * Kokkos::cos(phi_rand);
      pr(IPVZ,p) = vz_host;

      // identify parent MeshBlock for particle
      // currently implemented as verbose loop over potential parents
      pi(PGID,p) = gids; // default to first MeshBlock
      for (int m = 0; m < nmb_thispack; m++) {
        Real &x1min = size.d_view(m).x1min;                   // xmin
        Real &x1max = size.d_view(m).x1max;                   // xmax
        Real &x2min = size.d_view(m).x2min;                   // ymin
        Real &x2max = size.d_view(m).x2max;                   // ymax
        Real &x3min = size.d_view(m).x3min;                   // zmin
        Real &x3max = size.d_view(m).x3max;                   // zmax
        if ((pr(IPX,p) >= x1min) && (pr(IPX,p) <= x1max) &&
            (pr(IPY,p) >= x2min) && (pr(IPY,p) <= x2max) &&
            (pr(IPZ,p) >= x3min) && (pr(IPZ,p) <= x3max)) {
          pi(PGID,p) = gids + m;
          break;
        } // end mb boundary check
      } // end mb loop

      Kokkos::printf("Particle %d: pos=(%f,%f,%f), vel=(%f,%f,%f), parent=%d\n", p, pr(IPX,p), pr(IPY,p), pr(IPZ,p), pr(IPVX,p), pr(IPVY,p), pr(IPVZ,p), pi(PGID,p));

      // free state for use by other threads
      rand_pool64.free_state(rand_gen);  
    });
    */
  } // end particle init

  std::cout << "Completed ProblemGenerator::UserProblem on rank " << global_variable::my_rank << std::endl;
} // end ProblemGenerator
