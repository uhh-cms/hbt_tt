import numpy as np
import torch

from hist import Hist
from dataclasses import dataclass
from pathlib import Path
import awkward as ak
from termcolor import colored
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

import sys
sys.path.append("/afs/desy.de/user/h/hergesk/repos/hbt_tt/dnn_evaluation/modules")
from modules import logit
from IPython import embed

"""
This script features all important classes and functions for the different significance plots.
"""

class SigLoader:
    """
    calculates and stores the 3x3 tt background significance values for
    - 3 categories: etau, mutau, tautau
    - times 3 W decay modes: dl, sl, fh

    input: significances of baseline DNN (dict)
    """
    def __init__(self, baseline: pd.DataFrame):
        self.baseline = baseline

    def make_matrix(self, sigs: pd.DataFrame, plotting_label: str, save_path: str):
        """calculates a sig matrix from the input dict.
        calculates the difference to the baseline values
        and plots it as a colormap."""
        fig, ax = plt.subplots(figsize=(5, 4))
        cell_color = "#B382C2"
        # Cells
        cmap = LinearSegmentedColormap.from_list(
        "blue_rose",
        ["#2D22BE", "#FFFFFF", "#DF285F"
        ]
)


        differences = sigs - self.baseline
        norm = Normalize(vmin=-0.4, vmax=0.4)#(vmin=-0.12, vmax=0.12)

        for row in range(3):
            for col in range(3):
                diff = differences.iloc[row, col]
                cell_color = cmap(int(norm(diff) * 255)) # cmap expects value from 0 to 255

                ax.add_patch(
                    Rectangle(
                        (col - 0.5, row - 0.5), 1, 1, facecolor=cell_color, alpha=1, edgecolor="0.65", linewidth=0.8)
                )
                ax.text(
                    col, row,
                    f"{sigs.iloc[row, col]:.4f}", # take corresponding sig from dataframe and round to exactly 4 decimal nb
                    ha="center", va="center", fontsize=12
                )

        for j, col in zip([0,1,2], [r"$e\tau$", r"$\mu\tau$", r"$\tau\tau$"]):
            ax.text(
                (j + 0.5) / 3, 1.04, col, transform=ax.transAxes, ha="center", va="bottom", fontsize=11
            )

        ax.set_yticks(range(3))
        ax.set_yticklabels(["tt dl", "tt sl", "tt fh"], fontsize=11)
        ax.set_xticks([]) # no x ticks as i did this manually in the loop above
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)


        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        # fig.colorbar(sm, ax=ax, label=r"$\Delta\text{ } Z_A$ to baseline")

        ax.set_title(f"(dl,sl,fh) = {plotting_label}", fontsize=13, pad=32)
        cbar.ax.set_title(r"$Z_A - Z_{A, Baseline}$", fontsize=10, pad=15, x=1.7)

        ax.tick_params(which="both", length=0)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.show()

