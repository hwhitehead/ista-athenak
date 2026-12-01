import sys, os, re
import numpy as np
import matplotlib.pyplot as plt
import h5py
from matplotlib import patches as Patches

vis_python = os.path.join(os.path.dirname(__file__), '../vis/python')
if vis_python not in sys.path: sys.path.append(vis_python)
import athena_read

from ista_classes import HydroDataAthenaK, NBody

def set_plot_defaults(use_tex=True):
    """
        Assigns default matplotlib settings before figure creation

        Parameters
        ----------
        use_tex : bool
            Boolean to use full tex rendering or MathTex
    """
    ## FIGURE

    # test for tex environment
    if use_tex:
        plt.rcParams["text.usetex"] = "True"
        plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

        # FONT
        plt.rcParams['font.serif'] = ['cm']
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['cm']
    else:
        plt.rcParams["text.usetex"] = "False"

    plt.rcParams['font.size'] = 8  # defval 18
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['legend.fontsize'] = 8
    plt.rcParams['axes.titlesize'] = 8
    plt.rcParams['axes.labelsize'] = 8
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams["lines.linewidth"] = 2.2
    ## TICKS
    plt.rcParams['xtick.top'] = 'False'
    plt.rcParams['xtick.bottom'] = 'True'
    plt.rcParams['xtick.minor.visible'] = 'True'
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['ytick.left'] = 'True'
    plt.rcParams['ytick.right'] = 'True'
    plt.rcParams['ytick.minor.visible'] = 'True'
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['xtick.major.width'] = 1.5
    plt.rcParams['xtick.minor.width'] = 1
    plt.rcParams['xtick.major.size'] = 3
    plt.rcParams['xtick.minor.size'] = 9 / 4
    plt.rcParams['ytick.major.width'] = 1.5
    plt.rcParams['ytick.minor.width'] = 1
    plt.rcParams['ytick.major.size'] = 3
    plt.rcParams['ytick.minor.size'] = 9 / 4


def in_bounds(test_data, bounds):

    # require test_data and bounds to have same top-level length
    # test_span can be single data point, or extended N-dim block
    # bounds can be full span in each dim, or endpoints but must be ordered and array-like

    # compare binding across arbitrary number of dimensions
    for test_span, bound in zip(test_data, bounds):
        if np.min(test_span) > bound[-1]:
            return False
        elif np.max(test_span) < bound[0]:
            return False

    return True


def iterate_tde_wide(load_dir, save_dir, hist_str, nspan, title_str=None, scale=1):

    axis = 2
    slice_pos = 0
    vdata = {"v0" : 1.0,
             "vmin": -4,
             "vmax": 1,
             "cmap": "magma"}

    xlims_in = [-0.04 * scale, 0.04 * scale]
    ylims_in = [-0.02 * scale, 0.02 * scale]
    w_in = xlims_in[1] - xlims_in[0]
    h_in = ylims_in[1] - ylims_in[0]
    h_over_w_in = h_in / w_in

    xlims_wide = [-0.34, 0.275]
    ylims_wide = [-0.14, 0.14]
    h_over_w_wide = (ylims_wide[1] - ylims_wide[0]) / (xlims_wide[1] - xlims_wide[0])

    set_plot_defaults(use_tex=False)
    wfig = 20.0 / 3
    width_ratios = np.array([1,0.025])
    height_ratios = np.array([h_over_w_wide])
    h_over_w = np.sum(height_ratios) / np.sum(width_ratios)
    fig = plt.figure(figsize=(wfig, h_over_w_wide * wfig))
    gs = fig.add_gridspec(1,2,height_ratios=height_ratios,width_ratios=width_ratios)
    ax_wide = fig.add_subplot(gs[:,0])
    cax = fig.add_subplot(gs[:,1])
    w_inset = 0.225
    h_inset = w_inset * h_over_w_in
    inset_bounds0 = [-0.32, 0.01, w_inset, h_inset]
    inset_bounds1 = [-0.32, -0.01- h_inset, w_inset, h_inset]
    ax_in0 = ax_wide.inset_axes(bounds=inset_bounds0, transform=ax_wide.transData)
    ax_in1 = ax_wide.inset_axes(bounds=inset_bounds1, transform=ax_wide.transData)
    axes_all = [ax_wide, ax_in0, ax_in1]
    axes_in = [ax_in0, ax_in1]
    for ax in axes_in:
        ax.set_xlim(xlims_in)
        ax.set_ylim(ylims_in)
        for spine in ["right", "left", "top", "bottom"]:
            ax.spines[spine].set_color("w")
            ax.spines[spine].set_alpha(0.5)
            if ax == ax_in1:
                ax.spines[spine].set_linestyle("dashed")
    for ax in axes_all:
        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)
        ax.set_facecolor("k")
    ax_wide.set_xlim(xlims_wide)
    ax_wide.set_ylim(ylims_wide)
    if title_str is not None:
        ax_wide.set_title(title_str)
    plt.subplots_adjust(hspace=0, wspace=0)

    hist_data = athena_read.hst(hist_str)
    P_bin = 2 * np.pi / np.sqrt(hist_data["m0"][0] + hist_data["m1"][0])
    t_hist = hist_data["time"]
    ax_wide.plot(hist_data["x0"], hist_data["y0"], color='r', alpha=0.5, zorder=-5,lw=1)
    ax_wide.plot(hist_data["x1"], hist_data["y1"], color='b', alpha=0.5, zorder=-5,lw=1)

    sm = plt.cm.ScalarMappable(cmap=vdata["cmap"], norm=plt.Normalize(vmin=vdata["vmin"],vmax=vdata["vmax"]))
    fig.colorbar(sm, cax=cax, orientation="vertical")
    cax.set_ylabel(r"$\log_{10}(\rho / \rho_0)$")
    # cax.set_yticks([-2.5, -2, -1.5, -1, -0.5, 0, 0.5])

    img_count = 0
    built_levelled_cmaps = False
    bg_thresh = vdata["vmin"]
    for m in range(*nspan):
        pcs = []
        patches = []
        # load hydro data
        load_str = os.path.join(load_dir, "nbody.hydro_w." + str(m).zfill(5) + ".athdf")
        try:
            HData = HydroDataAthenaK(load_str)
            t_index = np.where(t_hist >= HData.Time)[0][0]
        except:
            print("Reached end of valid snapshot iteration (m = {0} inaccessible)".format(m))
            break
        prim_pos = [hist_data["x0"][t_index], hist_data["y0"][t_index]]
        sec_pos = [hist_data["x1"][t_index], hist_data["y1"][t_index]]
        prim_border = Patches.Rectangle((prim_pos[0] - 0.5 * w_in, prim_pos[1] - 0.5 * h_in), w_in, h_in, edgecolor='w', fill=False, linestyle="dashed", zorder=10, alpha=0.5)
        sec_border = Patches.Rectangle((sec_pos[0] - 0.5 * w_in, sec_pos[1] - 0.5 * h_in), w_in, h_in, edgecolor='w', fill=False, linestyle="solid", zorder=10, alpha=0.5)
        patches.append(ax_wide.add_artist(prim_border))
        patches.append(ax_wide.add_artist(sec_border))
        for n in range(HData.NumMeshBlocks):
            x_mb = HData.x[n, :]
            y_mb = HData.y[n, :]
            xx_mb, yy_mb = np.meshgrid(x_mb, y_mb)
            cc_mb = np.log10(HData.rho[n, 0, :, :])
            cc_mb[cc_mb < bg_thresh] = np.nan
            if np.all(np.isnan(cc_mb)): continue
            pcs.append(ax_wide.pcolormesh(xx_mb, yy_mb, cc_mb,
                          vmin=vdata["vmin"], vmax=vdata["vmax"], cmap="magma"))
            if in_bounds([x_mb - sec_pos[0], y_mb - sec_pos[1]], [xlims_in, ylims_in]):
                pcs.append(ax_in0.pcolormesh(xx_mb - sec_pos[0], yy_mb - sec_pos[1], cc_mb,
                              vmin=vdata["vmin"], vmax=vdata["vmax"], cmap="magma"))
            if in_bounds([x_mb - prim_pos[0], y_mb - prim_pos[1]], [xlims_in, ylims_in]):
                pcs.append(ax_in1.pcolormesh(xx_mb - prim_pos[0], yy_mb - prim_pos[1], cc_mb,
                              vmin=vdata["vmin"], vmax=vdata["vmax"], cmap="magma"))

        # save image and cleanup for next
        save_str = os.path.join(save_dir, "img" + str(img_count).zfill(5) + ".png")
        fig.savefig(save_str, dpi=300, bbox_inches="tight")
        for pc in pcs: pc.remove()
        for patch in patches: patch.remove()

        img_count += 1

    plt.close("all")

def compute_mass_evo(load_dir, hist_str,save_str, skip = 10):

    dz = 0.1
    axis = 2
    slice_pos = 0
    bounds_2d = np.zeros(shape=(2, 2))
    bounds_2d[0, 0] = -1  # whole domain
    bounds_2d[0, 1] = 3
    bounds_2d[1, 0] = -1
    bounds_2d[1, 1] = 1

    hist_data = athena_read.hst(hist_str)
    P_bin = 2 * np.pi / np.sqrt(hist_data["m0"][0] + hist_data["m1"][0])
    t_hist = hist_data["time"]
    r_12 = np.sqrt(np.power(hist_data["x0"] - hist_data["x1"], 2) + np.power(hist_data["y0"] - hist_data["y1"], 2))
    r_H_ar = r_12 * np.cbrt(hist_data["m1"] / (3 * hist_data["m0"]))
    r_H_sqr = np.power(r_H_ar, 2.0)

    r_prim_sqr = 0.05 ** 2
    m_H_ar = []
    m_prim_ar = []
    t_H_ar = []

    for m in range(0, 1000,skip):
        # load hydro data
        load_str = os.path.join(load_dir, "nbody.hydro_w." + str(m).zfill(5) + ".athdf")
        try:
            HData = HydroDataAthenaK(load_str)
            print(HData.NumMeshBlocks)
        except:
            break
        t_index = np.where(t_hist >= HData.Time)[0][0]
        data, levels = HData.inhomo_slice(axis=axis, slice_pos=slice_pos, slice_vars=["rho"], bounds_2d=bounds_2d)
        dx0 = data["x"] - hist_data["x0"][t_index]
        dy0 = data["y"] - hist_data["y0"][t_index]
        dx1 = data["x"] - hist_data["x1"][t_index]
        dy1 = data["y"] - hist_data["y1"][t_index]
        dr0_sqr = dx0 ** 2 + dy0 ** 2
        dr1_sqr = dx1 ** 2 + dy1 ** 2
        num_in_slice = np.size(levels)
        m_H = 0
        m_prim = 0
        for n in range(0, num_in_slice):
            in_prim = (dr0_sqr[n,:,:] < r_prim_sqr)
            in_Hill = (dr1_sqr[n,:,:] < r_H_sqr[t_index])
            in_prim = in_prim & ~in_Hill
            cell_volume = (data["x"][n,0,1] - data["x"][n,0,0]) * (data["y"][n,1,0] - data["y"][n,0,0]) * dz
            m_H += np.sum(data["rho"][n,:,:][in_Hill]) * cell_volume
            m_prim += np.sum(data["rho"][n,:,:][in_prim]) * cell_volume
        m_prim_ar.append(m_prim)
        m_H_ar.append(m_H)
        t_H_ar.append(HData.Time)

    data_to_save = np.vstack((np.array(t_H_ar), np.array(m_prim_ar), np.array(m_H_ar)))
    np.save(save_str, data_to_save)

if __name__ == "__main__":

    sim_dir = "/nfs/scistore24/haimagrp/hwhitehe/athenak_wdir/tde_prod/tde_Pq0.1b0.5e0.9_long"
    # iterate_tde_wide(load_dir = os.path.join(sim_dir, "bin"), 
    #                 save_dir = os.path.join(sim_dir, "img"), 
    #                 hist_str = os.path.join(sim_dir, "nbody.user.hst"), 
    #                 nspan = (0, 1000, 2), 
    #                 title_str = r"$q=0.1$, $b=0.5$, $e=0.9$", 
    #                 scale = 1)
    compute_mass_evo(load_dir = os.path.join(sim_dir, "bin"), 
                    hist_str = os.path.join(sim_dir, "nbody.user.hst"), 
                    save_str = os.path.join(sim_dir, "mass_evo.npy"), 
                    skip = 1)