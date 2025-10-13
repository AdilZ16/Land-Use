"""
Created on: 9/23/2025
Original author: Adil Zaheer
"""
import os
import caf.base as cb
import matplotlib
import pandas as pd
from pathlib import Path

from caf.base import DVector

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import glob
import matplotlib.lines as mlines


def standardise_dataframe_columns(df, target_order=None):
    if target_order is None:
        target_order = ['car_availability', 'accom_h', 'ns_sec', 'adults', 'children',
                        'adult_nssec', 'total']

    # get geo columns
    geo_cols = [col for col in df.columns if col not in target_order]

    # new column order
    new_order = target_order + geo_cols

    return df[new_order]


def plot_car_ownership_by_classification(df1: pd.DataFrame,
                                         df2: pd.DataFrame,
                                         nts: pd.DataFrame,
                                         classification_col: str,
                                         output_path: Path,
                                         df1_label: str,
                                         df2_label: str):
    # Get geo columns
    categorical_cols = ['car_availability', 'accom_h', 'ns_sec', 'adults', 'children',
                        'adult_nssec'] # removed total
    df1_std = standardise_dataframe_columns(df1, categorical_cols).copy()
    df2_std = standardise_dataframe_columns(df2, categorical_cols).copy()
    nts_std = standardise_dataframe_columns(nts, categorical_cols).copy()

    geo_cols_1 = [col for col in df1_std.columns if col not in categorical_cols]
    geo_cols_2 = [col for col in df2_std.columns if col not in categorical_cols]

    # average car ownership across geo
    df1_std['avg_car_ownership'] = df1_std[geo_cols_1].mean(axis=1)
    df2_std['avg_car_ownership'] = df2_std[geo_cols_2].mean(axis=1)

    # Group by classification and take mean of the averages
    grouped1 = df1_std.groupby(classification_col)['avg_car_ownership'].mean().reset_index()
    grouped2 = df2_std.groupby(classification_col)['avg_car_ownership'].mean().reset_index()

    grouped1 = grouped1.sort_values(classification_col)
    grouped2 = grouped2.sort_values(classification_col)

    # adding absolute differences
    # Merge on classification_col to align values
    merged = pd.merge(grouped1, grouped2, on=classification_col, suffixes=('_df1', '_df2'))
    merged['abs_diff'] = merged['avg_car_ownership_df1'] - merged['avg_car_ownership_df2']
    merged['pct_diff'] = 100 * (
                merged['avg_car_ownership_df1'] - merged['avg_car_ownership_df2']) / merged[
                             'avg_car_ownership_df2'] # per diff relative to df2

    plt.figure(figsize=(10, 6))

    line1, = plt.plot(grouped1[classification_col], grouped1['avg_car_ownership'],
             marker='o', linewidth=2, markersize=8, color='steelblue', label=df1_label) # comma next to line1 to unpack list, get 1st value

    line2, = plt.plot(grouped2[classification_col], grouped2['avg_car_ownership'],
             marker='s', linewidth=2, markersize=8, color='crimson', label=df2_label,
             linestyle='--')

    # adding nts to plots
    grouped_nts = nts_std.groupby(classification_col)['avg_car_ownership'].mean().reset_index()
    line3, = plt.plot(
        grouped_nts[classification_col],
        grouped_nts['avg_car_ownership'],
        marker='^',
        linewidth=2,
        markersize=8,
        color='forestgreen',
        linestyle=':',
        label='NTS'
    )

    # working out best position for abs diff annotation
    y_max = max(grouped1['avg_car_ownership'].max(), grouped2['avg_car_ownership'].max())
    y_min = min(grouped1['avg_car_ownership'].min(), grouped2['avg_car_ownership'].min())
    y_range = y_max - y_min
    y_offset = 0.05 * y_range if y_range > 0 else 0.05  # offset is 5% of the y‑range

    # adding abs diff text
    for _, row in merged.iterrows():
        x = row[classification_col]
        y_top = max(row['avg_car_ownership_df1'], row['avg_car_ownership_df2'])
        diff = row['abs_diff']
        plt.text(x, y_top + y_offset, f"{diff:+.2f} pp", ha='center', fontsize=9, color='red')

    # dummy handle for abs diff text
    dummy_text = mlines.Line2D([], [], color='none', marker='', linestyle='',
                               label='Red text = absolute difference (pp is perc points)')

    plt.xlabel(f'{classification_col.replace("_", " ").title()}')
    plt.ylabel('Car Ownership (%)')
    plt.title(f'Car Ownership Comparison by {classification_col.replace("_", " ").title()}')
    plt.legend(handles=[line1, line2, line3, dummy_text], loc='best')
    plt.grid(True, alpha=0.3)

    # x-ticks to include all unique values from both datasets
    all_x_values = sorted(
        set(list(grouped1[classification_col]) + list(grouped2[classification_col])))
    plt.xticks(all_x_values)

    # Set y-axis
    max_y = max(grouped1['avg_car_ownership'].max(), grouped2['avg_car_ownership'].max())
    min_y = min(grouped1['avg_car_ownership'].min(), grouped2['avg_car_ownership'].min())

    y_range = max_y - min_y
    plt.ylim(max(0, min_y - 0.1 * y_range), max_y + 0.1 * y_range)

    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{classification_col}.jpeg'), dpi=300,
                bbox_inches='tight')
    plt.close()
    return


def testing_differences(df1: pd.DataFrame, df2: pd.DataFrame,
                        output_path: Path, output_name: str):
    res = df1.compare(df2)

    if not res.empty:
        print(f"Differences found: {res.shape[0]} rows differ")
        out_file = output_path / output_name
        res.to_csv(out_file)
        print(f"Saved differences to {out_file}")
    else:
        print("No differences found.")


def main_norcom_vs_census_vs_nts(folder_path_norcom: Path,
                                 folder_path_census: Path,
                                 classification_cols: list[str],
                                 output_path: Path,
                                 nts_path: Path):
    processed_nts = process_nts(nts_path=nts_path,
                                output_path=output_path)

    paths_norcom = glob.glob(os.path.join(folder_path_norcom) + '/**/*.hdf', recursive=True)
    paths_census = glob.glob(os.path.join(folder_path_census) + '/**/*.hdf', recursive=True)

    norcom = {}
    census = {}

    for path in paths_norcom:
        _, file_name = os.path.split(path)
        name = os.path.splitext(file_name)[0]
        norcom[name] = path

    for path in paths_census:
        _, file_name = os.path.split(path)
        name = os.path.splitext(file_name)[0]
        census[name] = path

    common_keys = set(norcom.keys()) & set(census.keys())

    missing_in_census = set(norcom.keys()) - set(census.keys())
    missing_in_norcom = set(census.keys()) - set(norcom.keys())
    if missing_in_census:
        print("Files missing in Census:", missing_in_census)
    if missing_in_norcom:
        print("Files missing in NorCOM:", missing_in_norcom)

    for k in common_keys:
        v = norcom[k]
        vc = census[k]

        dvec1: DVector = cb.DVector.load(v)
        dvec2: DVector = cb.DVector.load(vc)
        df1: pd.DataFrame = dvec1.data.reset_index()
        df2: pd.DataFrame = dvec2.data.reset_index()

        for col in classification_cols:
            print(f"Processing {col} for {v}")
            region = k.split("_")[1]  # so I can get the name e.g. EoE
            subdir = os.path.join(output_path, region)
            os.makedirs(subdir, exist_ok=True)

            if str(region) in processed_nts.columns:
                nts = processed_nts[classification_cols + [region]]
                nts = nts.rename(columns={region: 'avg_car_ownership'})
                plot_car_ownership_by_classification(
                    df1, df2, nts,
                    classification_col=col,
                    output_path=subdir,
                    df1_label="NorCOM",
                    df2_label="Census"
                )
            else:
                raise ValueError(f"NTS does not have correct geography for {region}")

    return


def process_nts(nts_path: Path,
                output_path: Path):
    nts = pd.read_csv(nts_path)
    nts = nts[['children', 'accom_h', 'ns_sec', 'adults',
               'car_availability', 'numcarvan', 'GOR']]

    # remove -1, unsure what that is?
    nts = nts[nts['accom_h'] != -1]

    # refactor car availability to 123 from 012
    nts['car_availability'] = nts['car_availability'].map({0: 1, 1: 2, 2: 3})

    # create adult_nssec column
    nts['adult_nssec'] = (nts['ns_sec'] - 1) * 3 + nts['adults']

    # remove duplicates to get one record per hh
    # nts = nts.drop_duplicates(['hholdoslaua_b01id'])

    grouped = (
        nts.groupby(
            ['children', 'accom_h', 'ns_sec', 'adults', 'car_availability', 'GOR', 'adult_nssec']
        )['numcarvan']
        .mean()
        .reset_index()
    )
    wide = grouped.pivot_table(
        index=['children', 'accom_h', 'ns_sec', 'adults', 'car_availability', 'adult_nssec'],
        columns='GOR',
        values='numcarvan'
    ).reset_index()

    wide = wide.rename(columns={'East Midlands': 'EM', 'East of England': 'EoE', 'London': 'Lon',
                                'North East': 'NE', 'North West': 'NW', 'Scotland': 'Scotland',
                                'South East': 'SE', 'South West': 'SW', 'Wales': 'Wales',
                                'West Midlands': 'WM', 'Yorkshire and the Humber': 'YH'})

    wide.to_csv(os.path.join(output_path, 'nts_processed_to_plot.csv'), index=False)

    return wide

if __name__ == "__main__":

    main_norcom_vs_census_vs_nts(folder_path_norcom=r"E:\2025 work streams\norcom_mvp+\qa\input_norcom",
                                 folder_path_census=r"E:\2025 work streams\norcom_mvp+\qa\input_census",
                                 classification_cols=['car_availability', 'accom_h', 'ns_sec', 'adults', 'children', 'adult_nssec'],
                                 output_path=r"E:\2025 work streams\norcom_mvp+\qa\output_graphs_v2",
                                 nts_path=r"E:\2025 work streams\norcom_mvp+\qa\input_nts\nts_hh_data_v6_w2adjusted-v3.csv")

# children: 1 = none 2 = some
# accom_h: ignore -1? 1: 'Whole house or bungalow: Detached', 2: 'Whole house or bungalow: Semi-detached', 3: 'Whole house or bungalow: Terraced', 4: 'Flat, maisonette or apartment', 5: 'A caravan or other mobile or temporary structure'
# ns_sec: 1: HRP managerial / professional, 2: HRP intermediate / technical, 3: HRP semi-routine / routine, 4: HRP never worked / long-term unemployed, 5: HRP no category, inc. full-time student
# adults: 1, 2, 3
# car_availability: 0, 1, 2

# TODO run nts through other code with nans (ignore them), plot and see how it looks. skip record for that nan

"""children = ['Household with no children or all children non-dependent', 'Household with one or more dependent children']
adult_nssec = ['ns_1_adults_1', 'ns_1_adults_2', 'ns_1_adults_3', 
               'ns_2_adults_1', 'ns_2_adults_2', 'ns_2_adults_3', 
               'ns_3_adult...lts_2', 'ns_3_adults_3', 'ns_4_adults_1', 
               'ns_4_adults_2', 'ns_4_adults_3', 'ns_5_adults_1', 
               'ns_5_adults_2', 'ns_5_adults_3']
accom_h = ['Whole house or bungalow: Detached', 'Whole house or bungalow: Semi-detached', 
           'Whole house or bungalow: Terraced', 'Flat, maisonette or apartment', 
           'A caravan or other mobile or temporary structure']
ns_sec = ['HRP managerial / professional', 'HRP intermediate / technical', 
          'HRP semi-routine / routine', 'HRP never worked / long-term unemployed', 
          'HRP no category, inc. full-time student']
adults = ['No adults or 1 adult in household', '2 adults in household', '3 or more adults in household']
car_availability = ['No cars or vans in household', '1 car or van in household', '2 or more cars or vans in household']"""
