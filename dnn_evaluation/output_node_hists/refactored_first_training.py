import itertools
from multiprocessing.util import debug
import torch
import awkward as ak
import hist
from hist import Hist
import numpy as np
import matplotlib.pyplot as plt
import functools
import operator
from termcolor import colored
from IPython import embed

import sys
sys.path.append("/afs/desy.de/user/h/hergesk/repos/hbt_tt/dnn_evaluation/modules")
from modules import logit, identity, asimov_significance, flats_binning, add_flow_bin
from hist_utils import ProcessLoader, Process, HistFab

"""
This script plots asimov significance and DNN output node score for the first trained DNN's,
which sample the tt background in different ways concerning their W decay mode
meaning di-leptonic, semi-leptonic and full-hadronic W decay. A  flat-s binning is used.
The data is split into etau, mutau, tautau categories and a btag cut is used (res1b).

Script structure:
line 63-105 is only used to compute the total Asimov significance.
Then, the data is further split into categories.
"""
n_bins = 10
eps = 1e-6 # set eps=0 for normal scale
lower_border_flats = -50# set to 0 for lin scale
# upper_border = 12# set to 1 for lin scale
func = identity

label_color = "#BE4242"

path_dnn = "/data/dust/user/hergesk/HH_DNN/evaluation"
path_old_dnn = "/data/dust/user/wolfmor/hh2bbtautau/background_characterization/prod24"
process_loader = ProcessLoader()

data_dnn_outputs = [
    # my DNNs oversampling dl
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_baseline_fold0_test.pt", label="fullsim-baseline", description="(1,1,1)"),
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_1p511_fold0_test.pt", label="1p5_1_1", description="(1.5,1,1)"),
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_211_fold0_test.pt", label="2_1_1", description="(2,1,1)"),
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_11p51_fold0_test.pt", label="1_1p5_1", description="(1,1.5,1)"),
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_121_fold0_test.pt", label="1_2_1", description="(1,2,1)"),
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_1p51p51_fold0_test.pt", label="1p5_1p5_1", description="(1.5,1.5,1)"),
    process_loader.load_process(path_dnn+"/c2163789dc_era24_fullsim_221_fold0_test.pt", label="2_2_1", description="(2,2,1)")
    # sanity check: Marcel's old DNN
    #process_loader.load_process([path_old_dnn+"/tt_22pre_v14.parquet",
                                # path_old_dnn+"/hh_22pre_v14.parquet",
                                # path_old_dnn+"/dy_22pre_v14.parquet"
                                #],
                                 #label="input_file", description="original input file")
]

print(colored ("data loaded, starting analysis now.", "yellow"))
for output in data_dnn_outputs:
    print(f"Processing label {output.label}")
    ###
    # first calculate total sig (before splitting events in categories)
    hists = [HistFab("all_tt_hist", ["tt_dl", "tt_sl", "tt_fh"], "red", "tt: all events", flavor=output.flavor),
        HistFab("sl_hist", ["tt_sl"], "#009E73", "tt: sl events", flavor=output.flavor),
        HistFab("dl_hist", ["tt_dl"], "orange", "tt: dl events", flavor=output.flavor),# or
        HistFab("fh_hist", ["tt_fh"], 'tab:pink', "tt: fh events", flavor=output.flavor),
        HistFab("dy_hist", ["dy"], "#8D99AE", "dy: all events", flavor=output.flavor),# '#3B5B92'
        HistFab("hh_hist", ["hh"], "black", "hh: all events", flavor=output.flavor)
    ]
    # get bin edges for flat s binning
    if output.flavor == "torch_tensor":
        bin_edges = flats_binning(output.events["hh"]["scores"][:, 0], bin_num = n_bins, hist_edge_l=lower_border_flats)[2]
    if output.flavor == "ak_array":
        bin_edges = flats_binning(torch.from_numpy(ak.to_numpy(logit(output.events["hh"].run3_dnn_moe_hh))), bin_num = n_bins, hist_edge_l=lower_border_flats)[2]
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    lower_border = bin_edges[0]
    upper_border = 15
    # upper_border = bin_edges[-1]
    histograms = {}
    for h in hists:
        histogram = h.create_hist_flats(bin_edges)
        h.fill_hist(
            histogram,
            func,
            output)
        histograms[h.name] = histogram

    # significances and errors computed for the titles, before splitting into categories
    tot_sig_all_binned, tot_error_sig_all_binned = asimov_significance(histograms["hh_hist"], histograms["dy_hist"], histograms["fh_hist"], histograms["dl_hist"], histograms["sl_hist"], error_type="poisson_weighted")
    tot_sig_all = np.sqrt(np.sum(np.square(tot_sig_all_binned)))
    tot_error_all = [[((1/tot_sig_all) * np.sqrt(np.sum(np.square(tot_error_sig_all_binned[0] * tot_sig_all_binned))))],
                    [((1/tot_sig_all) * np.sqrt(np.sum(np.square(tot_error_sig_all_binned[1] * tot_sig_all_binned))))]]
    # tot_sig_dl, tot_error_sig_dl = asimov_significance(histograms["hh_hist"], histograms["dl_hist"], error_type="poisson_weighted")
    # tot_sig_sl, tot_error_sig_sl = asimov_significance(histograms["hh_hist"], histograms["sl_hist"], error_type="poisson_weighted")
    # tot_sig_fh, tot_error_sig_fh = asimov_significance(histograms["hh_hist"], histograms["fh_hist"], error_type="poisson_weighted")
    for h in histograms:
        histograms[h].reset()
    ###
    # now split in categories and produce the subplots
    legend_handles = []
    legend_labels = []
    split_events = [
        output.split_into_categories("etau_res1b"),
        # output.split_into_categories("etau_res2b"),
        output.split_into_categories("mutau_res1b"),
        # output.split_into_categories("mutau_res2b"),
        output.split_into_categories("tautau_res1b"),
        # output.split_into_categories("tautau_res2b")
    ]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    for ax, d, small_title in zip(
            axs.flat,
            split_events,
            [r"$\mathbf{e\tau, res1b}$",
            # r"$\mathbf{e\tau, res2b}$",
            r"$\mathbf{\mu\tau, res1b}$",
            # r"$\mathbf{\mu\tau, res2b}$",
            r"$\mathbf{\tau\tau, res1b}$"
            #, r"$\mathbf{\tau\tau, res2b}$"
            ]
    ):
        # access all events
        # split the tt bg data in three processes
        # events_dict = d.get_events(dataset)

        hists = [HistFab("all_tt_hist", ["tt_dl", "tt_sl", "tt_fh"], "red", "tt: all events", flavor=d.flavor),
                    HistFab("sl_hist", ["tt_sl"], "#009E73", "tt: sl events", flavor=d.flavor),
                    HistFab("dl_hist", ["tt_dl"], "orange", "tt: dl events", flavor=d.flavor),# or
                    HistFab("fh_hist", ["tt_fh"], "#DF7DAE", "tt: fh events", flavor=d.flavor),
                    HistFab("dy_hist", ["dy"], "#8D99AE", "dy: all events", flavor=d.flavor),# '#3B5B92'
                    HistFab("hh_hist", ["hh"], "black", "hh: all events", flavor=d.flavor)
        ]
        # get bin edges for flat s binning
        # flat-s binning edges must be computed again, because they are different in etau, mutau, tautau category
        if d.flavor == "torch_tensor":
            bin_edges = flats_binning(d.events["hh"]["scores"][:, 0], bin_num = n_bins, hist_edge_l=lower_border_flats)[2]
        if d.flavor == "ak_array":
            bin_edges = flats_binning(torch.from_numpy(ak.to_numpy(logit(d.events["hh"].run3_dnn_moe_hh))), bin_num = n_bins, hist_edge_l=lower_border_flats)[2]

        histograms = {}
        for h in hists:
            histogram = h.create_hist_flats(bin_edges)
            h.fill_hist(
                histogram,
                func,
                d)
            histograms[h.name] = histogram

        # compute binned sigs
        sig_all, error_sig_all = asimov_significance(histograms["hh_hist"], histograms["dy_hist"], histograms["fh_hist"], histograms["dl_hist"], histograms["sl_hist"], error_type="poisson_weighted")
        sig_dl, error_sig_dl = asimov_significance(histograms["hh_hist"], histograms["dl_hist"], error_type="poisson_weighted")
        sig_sl, error_sig_sl = asimov_significance(histograms["hh_hist"], histograms["sl_hist"], error_type="poisson_weighted")
        sig_fh, error_sig_fh = asimov_significance(histograms["hh_hist"], histograms["fh_hist"], error_type="poisson_weighted")
        all_significances = [sig_all, sig_dl, sig_sl, sig_fh]
        all_errors = [error_sig_all, error_sig_dl, error_sig_sl, error_sig_fh]

        # compute total sigs
        all_sig_tot = [np.sqrt(np.sum(np.square(s))) for s in all_significances]
        all_err_tot = [[],[]]
        for i in range(len(all_sig_tot)):
            all_err_tot[0].append((1/all_sig_tot[i]) * np.sqrt(np.sum(np.square(all_errors[i][0] * all_significances[i]))))
            all_err_tot[1].append((1/all_sig_tot[i]) * np.sqrt(np.sum(np.square(all_errors[i][1] * all_significances[i]))))

        scaling_factor = ((add_flow_bin(histograms["hh_hist"]).sum()+eps)/ (add_flow_bin(histograms["all_tt_hist"]).sum() + add_flow_bin(histograms["dy_hist"]).sum())+eps)**(-1)

        # ---
        # linspace used for plotting, not for binning
        x_lin_binedges = np.linspace(lower_border, upper_border, n_bins + 1)  # bin edges
        x_lin_bincenters = (x_lin_binedges[:-1] + x_lin_binedges[1:]) / 2  # bin centers
        # TODO: loop through hists instead of this error-prone stuff I'm doing here
        # ax1.stairs(add_flow_bin(histograms["all_tt_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='red', label=r"tt: all events")
        ax.stairs(add_flow_bin(histograms["sl_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor=hists[1].color, label=r"tt: sl decay")
        ax.stairs(add_flow_bin(histograms["dl_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor=hists[2].color, label=r"tt: dl decay")
        ax.stairs(add_flow_bin(histograms["fh_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor=hists[3].color, label=r"tt: fh decay")
        ax.stairs(add_flow_bin(histograms["hh_hist"])*scaling_factor, edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor=hists[5].color, label=fr"signal x scaling factor")
        ax.stairs(add_flow_bin(histograms["dy_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, linestyle="--", fill=False, edgecolor=hists[4].color, label=r"dy")

        ax.tick_params(axis='y', labelcolor='black')

        yaxis_sig = ax.twinx()
        yaxis_sig.set_ylabel(r"$\mathbf{Z_A}$", labelpad=4, color=label_color)
        yaxis_sig.yaxis.set_label_coords(1.04, 0.94)
        # for sig, error, sig_tot, label, color in zip(all_significances,
        #                                         all_errors,
        #                                         all_sig_tot,
        #                                         [r"$Z_A$: tt+dy", r"$Z_A$: tt dl", r"$Z_A$: tt sl", r"$Z_A$: tt fh"],
        #                                         colors):
        #     yaxis_sig.errorbar(x_lin_bincenters, sig, yerr=error, label=label+f"; total: {round(sig_tot, 2)}", color=color, alpha=1.0, elinewidth=0.5, capsize=2)# , errorevery=2
        yaxis_sig.errorbar(x_lin_bincenters, sig_all, yerr=error_sig_all, label=fr"$Z_A$ (total: ${round(tot_sig_all, 5)}^{{+{tot_error_all[0][0]:.3f}}}_{{-{tot_error_all[1][0]:.3f}}}$)", color="#BE4242", alpha=1.0, elinewidth=0.5, capsize=2)# , errorevery=2
        yaxis_sig.tick_params(axis='y', labelcolor=label_color)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = yaxis_sig.get_legend_handles_labels()

        if not legend_handles:
            legend_handles = lines1 + lines2
            legend_labels = labels1 + labels2

        ax.set_yscale("log")
        yaxis_sig.set_yscale("log")
        yaxis_sig.set_ylim(0, 1.1 * max(all_sig_tot))
        ax.set_ylim(0, 1.1 * 10**3)
        ax.set_ylabel(r"Events", labelpad=4)
        ax.yaxis.set_label_coords(-0.08, 0.94)

        # lower x axis with bin edges
        ax.set_xticks(x_lin_binedges)  # Set label locations.
        ax.set_xticklabels(np.arange(0,11,1))
        # rounded_xticklabels = [round(i, 2) for i in bin_edges]
        # ax.set_xticklabels(rounded_xticklabels, rotation=45)  # Set text labels.
        # ax.set_xlabel('HH output node')
        ax.set_xlabel("DNN output node score", labelpad=16, fontsize = 10)
        ax.text(
            1.0, -0.08,
            "Bin number",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize = 10
        )

        # upper x axis with bin numbers
        # ax_upper = ax.twiny()
        # ax_upper.set_xlim(ax.get_xlim())
        # ax_upper.set_xticks(x_lin_bincenters)
        # ax_upper.set_xticklabels(range(1,len(x_lin_binedges)), rotation=0)  # Set text labels.
        # ax_upper.set_xlabel('bin number')
        ax.set_title(small_title + fr" ($Z_A = {round(all_sig_tot[0], 6)}^{{+{all_err_tot[0][0]:.3f}}}_{{-{all_err_tot[1][0]:.3f}}}$)", fontsize=11, pad=10)
        for h in histograms:
            histograms[h].reset()
        # yaxis_sig.legend(lines1 + lines2, labels1 + labels2, loc='upper right', bbox_to_anchor=(1.38, 1))
    # plt.legend(fontsize="small")
    # ax1.set_ylim(bottom=1e-1)
    # fig.tight_layout()
    # fig.legend(
    #     legend_handles,
    #     legend_labels,
    #     loc="center right",
    #     bbox_to_anchor=(1.1, 0.5)
    # )
    fig.legend(
    legend_handles,
    legend_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.08),
    ncol=len(legend_labels),
    )
    fig.suptitle(fr"HH output node for signal ($\kappa_\lambda = 1, \kappa_t = 1$) and background; era 24; (dl, sl, fh) weighting: {d.description}; test data", ha="center", fontweight="bold", y=1.12)
    plt.savefig(f"images_ref/first_training_{d.label}_ttdy", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


################################################################################################
################################################################################################
################################################################################################
# loop without flat-s binning:
# lower_border = -14
# upper_border = 11

# for d in data_dnn_outputs:
#     print(f"Processing label {d.label}")
#     for dataset in ["training", "validation", "test"]:
#         print("processing dataset: ", dataset)
#         # access all events
#         # split the tt bg data in three processes
#         # events_dict = d.get_events(dataset)
#         hists = [HistFab("all_tt_hist", ["tt_dl", "tt_sl", "tt_fh"], "red", "tt: all events", flavor=d.flavor),
#                  HistFab("sl_hist", ["tt_sl"], 'green', "tt: sl events", flavor=d.flavor),
#                  HistFab("dl_hist", ["tt_dl"], 'blue', "tt: dl events", flavor=d.flavor),
#                  HistFab("fh_hist", ["tt_fh"], 'tab:brown', "tt: fh events", flavor=d.flavor),
#                  HistFab("dy_hist", ["dy"], 'tab:orange', "dy: all events", flavor=d.flavor),
#                  HistFab("hh_hist", ["hh"], "black", "hh: all events", flavor=d.flavor)
#         ]

#         histograms = {}
#         for h in hists:
#             histogram = h.create_hist(n_bins, lower_border, upper_border)
#             h.fill_hist(
#                 histogram,
#                 func,
#                 d)
#             histograms[h.name] = histogram
#         sig_all, error_sig_all = asimov_significance(histograms["hh_hist"], histograms["dy_hist"], histograms["fh_hist"], histograms["dl_hist"], histograms["sl_hist"], error_type="poisson_weighted")
#         sig_dl, error_sig_dl = asimov_significance(histograms["hh_hist"], histograms["dl_hist"], error_type="poisson_weighted")
#         sig_sl, error_sig_sl = asimov_significance(histograms["hh_hist"], histograms["sl_hist"], error_type="poisson_weighted")
#         sig_fh, error_sig_fh = asimov_significance(histograms["hh_hist"], histograms["fh_hist"], error_type="poisson_weighted")
#         all_significances = [sig_all, sig_dl, sig_sl, sig_fh]
#         all_errors = [error_sig_all, error_sig_dl, error_sig_sl, error_sig_fh]
#         all_sig_tot = [np.sqrt(np.sum(np.square(s))) for s in all_significances]
#         scaling_factor = ((add_flow_bin(histograms["hh_hist"]).sum()+eps)/ (add_flow_bin(histograms["all_tt_hist"]).sum() + add_flow_bin(histograms["dy_hist"]).sum())+eps)**(-1)

#         x = np.linspace(lower_border, upper_border, n_bins + 1)  # bin edges
#         x = (x[:-1] + x[1:]) / 2  # bin centers
#         # ---
#         x_lin_binedges = np.linspace(lower_border, upper_border, n_bins + 1)  # bin edges
#         x_lin_bincenters = (x_lin_binedges[:-1] + x_lin_binedges[1:]) / 2  # bin centers
#         fig, ax1 = plt.subplots(figsize=(9, 5))
#         fig.subplots_adjust(right=0.85)
#         ax1.stairs(add_flow_bin(histograms["all_tt_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='red', label=r"tt: all events")
#         ax1.stairs(add_flow_bin(histograms["sl_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='green', label=r"tt: sl decay")
#         ax1.stairs(add_flow_bin(histograms["dl_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='blue', label=r"tt: dl decay")
#         ax1.stairs(add_flow_bin(histograms["fh_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='tab:brown', label=r"tt: fh decay")
#         ax1.stairs(add_flow_bin(histograms["dy_hist"]), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='tab:orange', label=r"dy")
#         ax1.stairs(add_flow_bin(histograms["hh_hist"])*scaling_factor, edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor="black", label=fr"signal x {round(scaling_factor)}")

#         ax1.tick_params(axis='y', labelcolor='black')

#         yaxis_sig = ax1.twinx()
#         yaxis_sig.set_ylabel(r'asimov significance $Z_A$', color=label_color)
#         for sig, error, sig_tot, label, color in zip(all_significances,
#                                                 all_errors,
#                                                 all_sig_tot,
#                                                 [r"$Z_A$: tt+dy", r"$Z_A$: tt dl", r"$Z_A$: tt sl", r"$Z_A$: tt fh"],
#                                                 colors):
#             yaxis_sig.errorbar(x_lin_bincenters, sig, yerr=error, label=label+f"; total: {round(sig_tot, 2)}", color=color, alpha=1.0, elinewidth=0.5, capsize=2)# , errorevery=2
#         yaxis_sig.tick_params(axis='y', labelcolor=label_color)
#         lines1, labels1 = ax1.get_legend_handles_labels()
#         lines2, labels2 = yaxis_sig.get_legend_handles_labels()
#         ax1.set_yscale("log")
#         yaxis_sig.set_yscale("log")
#         ax1.set_ylabel('Number of events', color="black")
#         # lower x axis with bin edges
#         ax1.set_xticks(x_lin_binedges)  # Set label locations.
#         ax1.set_xticklabels(x_lin_binedges.round(2), rotation=45)  # Set text labels.
#         ax1.set_xlabel('HH output node')

#         # upper x axis with bin numbers
#         ax1_upper = ax1.twiny()
#         ax1_upper.set_xlim(ax1.get_xlim())
#         ax1_upper.set_xticks(x_lin_bincenters)
#         ax1_upper.set_xticklabels(range(1,len(x_lin_binedges)), rotation=0)  # Set text labels.
#         ax1_upper.set_xlabel('bin number')

#         yaxis_sig.legend(lines1 + lines2, labels1 + labels2, loc='upper right', bbox_to_anchor=(1.45, 1))
#         # plt.legend(fontsize="small")
#         # ax1.set_ylim(bottom=1e-1)
#         # fig.tight_layout()
#         plt.title(fr"HH output node for signal ($\kappa_\lambda = 1, \kappa_t = 1$) and background; {d.description}; {dataset} data; total Asimov significance: $Z_A$ = {round(all_sig_tot[0], 5)}", wrap=True, pad=13)
#         plt.savefig(f"images_ref/first_training_{d.label}_{dataset}_ttdy_regularbinning", dpi=300, bbox_inches='tight')
#         plt.show()
#         plt.close()
