import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dataframe_image as dfi
from termcolor import colored
from pathlib import Path
import json
from IPython import embed

"""
This script produces a table with the number of events in the cache for each process and era.
"""

# change this part depending on the cache hash you want to analyze
cache_hash = "c0f733215f"
eras = ["22pre", "22post", "23pre", "23post"]
cache_dir = Path("/data/dust/user/hergesk/HH_DNN/cache") / cache_hash

data = {}
for era in eras:
    with open(cache_dir / (era + "_pid_sizes.json"), "r") as file:
        data[era] = json.load(file)
df = pd.DataFrame(data)
print(colored("Data loaded.", "yellow"))

df = df.rename(index={
    '1100': 'tt sl',
    '1200': 'tt dl',
    '1300': 'tt fh',
    '21101': 'hh'
})

# now merge all dy entries
mask = df.index.astype(str).str.startswith('5')
df.loc['dy'] = df.loc[mask].sum()
mask = df.index.astype(str).str.startswith('5')
df = df.loc[~mask]

# add a total column
df.insert(4, "total", df.sum(axis=1))
# add a total in percent column
df.insert(5, "total [%]", round(df["total"] / df["total"].sum() * 100, 2))
embed()
df_styled = (
    # format the numbers with commas
    df.style
    .format("{:,.0f}", subset=eras + ["total"])
    .format("{:,.2f}", subset=["total [%]"])
    # # add vertical lines
    .set_table_styles([
        {"selector": "td, th",
         "props": [("border-right", "1px solid black")]}
    ])
    .set_caption("DNN training dataset statistics")
)
# format the numbers with commas
# df = df.style.format("tt sl", "tt dl", "tt fh", "hh", "dy", "{:,.0f}").format("total [%]", "{:,.2f}")
# df.style.format("{:,.0f}", subset=eras + ["total"]).format("{:,.2f}", subset=["total [%]"])
# # add vertical lines
# df = df.set_table_styles([
#     {"selector": "td, th", "props": [("border-right", "1px solid black")]}
# ])
df_styled.set_caption("DNN training dataset statistics")


# plot
dfi.export(df_styled, "cache_statistics.png", dpi=150)