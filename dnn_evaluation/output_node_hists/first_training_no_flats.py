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

n_bins = 10
lower_border = -14
upper_border = 11

func = logit
process_loader = ProcessLoader()
data = torch.load("/data/dust/user/hergesk/HH_DNN/evaluation/c2163789dc_era24_fullsim_baseline_fold0_test.pt", map_location=torch.device("cpu"))
dy_indices = []  # collect all dy indices
dy_indices = [k[1] for k in data[0].keys() if k[0] == "dy"]
dicts = [(data[0][("dy", i)]) for i in dy_indices]
# TODO: code is error-prone as new columns added to the NN output will not be adopted immediately
events_dy = {
    "scores": torch.cat([d["scores"] for d in dicts]),
    # skip event_weight as they're both in the product_of_weights column now
    # "event_weight": torch.cat([d["event_weight"] for d in dicts]),
    "normalization_weights": torch.cat(
                    [d["normalization_weights"] for d in dicts]
    ),
    "product_of_weights": torch.cat(
        [d["product_of_weights"] for d in dicts]
    ),
    "event_id": torch.cat([d["event_id"] for d in dicts]),
    "pair_type": torch.cat([d["pair_type"] for d in dicts]),
    "mask_exakt_1_bjet": torch.cat([d["mask_exakt_1_bjet"] for d in dicts]),        # base for res1b
    "mask_at_least_2_bjet": torch.cat([d["mask_at_least_2_bjet"] for d in dicts]),  # base for res2b
    "mask_di_tau": torch.cat([d["mask_di_tau"] for d in dicts]),                    # needed for res1b/res2b cuts
    "mask_di_bjet": torch.cat([d["mask_di_bjet"] for d in dicts]),                  # needed for res1b/res2b cuts
}

data = {
    "tt_dl": data[0][("tt", 1200)],
    "tt_fh": data[0][("tt", 1300)],
    "tt_sl": data[0][("tt", 1100)],
    "hh": data[0][("hh", 21101)],
    "dy": events_dy,
}

dl_hist = Hist(hist.axis.Regular(n_bins, -14, 11, name="dl_hist", label=r"", underflow=True, overflow=True), storage=hist.storage.Weight())
fh_hist = Hist(hist.axis.Regular(n_bins, -14, 11, name="fh_hist", label=r"", underflow=True, overflow=True), storage=hist.storage.Weight())
sl_hist = Hist(hist.axis.Regular(n_bins, -14, 11, name="sl_hist", label=r"", underflow=True, overflow=True), storage=hist.storage.Weight())
dy_hist = Hist(hist.axis.Regular(n_bins, -14, 11, name="dy_hist", label=r"", underflow=True, overflow=True), storage=hist.storage.Weight())
hh_hist = Hist(hist.axis.Regular(n_bins, -14, 11, name="hh_hist", label=r"", underflow=True, overflow=True), storage=hist.storage.Weight())
all_tt_hist = Hist(hist.axis.Regular(n_bins, -14, 11, name="all_tt_hist", label=r"", underflow=True, overflow=True), storage=hist.storage.Weight())
# fill
embed()
dl_hist.fill(func(data["tt_dl"]["scores"].numpy()[:, 0]), weight =data["tt_dl"]["product_of_weights"].numpy()* data["tt_dl"]["normalization_weights"].numpy())
fh_hist.fill(func(data["tt_fh"]["scores"].numpy()[:, 0]), weight =data["tt_fh"]["product_of_weights"].numpy()* data["tt_fh"]["normalization_weights"].numpy())
sl_hist.fill(func(data["tt_sl"]["scores"].numpy()[:, 0]), weight =data["tt_sl"]["product_of_weights"].numpy()* data["tt_sl"]["normalization_weights"].numpy())
dy_hist.fill(func(data["dy"]["scores"].numpy()[:, 0]), weight =data["dy"]["product_of_weights"].numpy()* data["dy"]["normalization_weights"].numpy())
hh_hist.fill(func(data["hh"]["scores"].numpy()[:, 0]), weight =data["hh"]["product_of_weights"].numpy()* data["hh"]["normalization_weights"].numpy())
all_tt_hist.fill(func(data["tt_dl"]["scores"].numpy()[:, 0]), weight =data["tt_dl"]["product_of_weights"].numpy()* data["tt_dl"]["normalization_weights"].numpy())
all_tt_hist.fill(func(data["tt_fh"]["scores"].numpy()[:, 0]), weight =data["tt_fh"]["product_of_weights"].numpy()* data["tt_fh"]["normalization_weights"].numpy())
all_tt_hist.fill(func(data["tt_sl"]["scores"].numpy()[:, 0]), weight =data["tt_sl"]["product_of_weights"].numpy()* data["tt_sl"]["normalization_weights"].numpy())

sig_all, error_sig_all = asimov_significance(hh_hist, all_tt_hist, dy_hist, error_type="poisson_weighted")

lower_border = -14
upper_border = 11
x = np.linspace(-14, 11, n_bins + 1)  # bin edges
x = (x[:-1] + x[1:]) / 2  # bin centers
# plot
fig, ax1 = plt.subplots(figsize=(9, 5))
fig.subplots_adjust(right=0.85)
ax1.stairs(add_flow_bin(all_tt_hist), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='red', label=r"tt: all events")
ax1.stairs(add_flow_bin(dy_hist), edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor='tab:pink', label=r"dy")
ax1.stairs(add_flow_bin(hh_hist)*scaling_factor, edges = x_lin_binedges, linewidth=1.5, baseline=0, fill=False, edgecolor="black", label=fr"signal x {round(scaling_factor)}")


for name, label, color in [
    ("all_tt_hist", r"$t\bar{t}$ total", "red"),
    ("sl_hist", r"$t\bar{t}$ semi-leptonic", "#009E73"),
    ("dl_hist", r"$t\bar{t}$ di-leptonic", "orange"),
    ("fh_hist", r"$t\bar{t}$ fully hadronic", "tab:pink"),
    ("dy_hist", "DY", "#8D99AE"),
    ("hh_hist", "HH signal", "black"),
]:
    ax.stairs(
        histograms[name].values(),
        edges=x,
        color=color,
        linewidth=1.5,
        label=label
    )
