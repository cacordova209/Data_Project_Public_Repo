"""EDA helpers for the wildfire non-renewal project (Checkpoint 3).

load_panel() builds the merged ZIP-year table from data/02-processed.
The plot_* functions draw graphs 5-8 of the EDA plan.

Contents:
    load_panel, zip_level, add_groups: data preparation.
    plot_hazard_hist (graph 5), plot_rate_vs_hazard (graph 6),
    plot_income_by_hazard (graph 7), plot_rate_by_hazard_income (graph 8),
    plot_rate_map (graph 9): plotting functions.

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

PROCESSED = 'data/02-processed'

# Shared look for every EDA figure
plt.rcParams.update({
    'figure.figsize': (8, 4.5),
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'font.size': 10,
})
PCT = mtick.PercentFormatter(xmax=1, decimals=0)


def load_panel(min_policies=0, path=PROCESSED):
    """Merged ZIP-year panel with the insurer-initiated non-renewal rate.

    Rows whose denominator is below `min_policies` get a missing rate.
        Reads the three cleaned files (CDI non-renewals, ACS income, CAL FIRE hazard
    share) and left-joins hazard and income onto the CDI table on ``zip``, so
    every CDI ZIP-year is kept. The rate is defined as::

        denominator     = Renewed + Insured-Initiated Nonrenewed
                          + Insurer-Initiated Nonrenewed
        nonrenewal_rate = Insurer-Initiated Nonrenewed / denominator

    The rate is set to missing when `denominator` is below
    `max(min_policies, 1)`, so rows with a zero denominator are always
    missing, whatever `min_policies` is.

    Args:
        min_policies (int): Minimum denominator needed to keep a ZIP-year's
            rate. Default 0, which only blanks the zero-denominator rows.
        path (str): Folder containing `cdi_nonrenewals.csv`,
            `acs_income.csv` and `fhsz_by_zip.csv`. Default
            `'data/02-processed'`.

    Returns:
        pandas.DataFrame: One row per ZIP-year (15,521 rows with the current
        data). Has the CDI columns plus `denominator`, `nonrenewal_rate`,
        the hazard columns (`zip_area_m2`, `hazard_area_m2`,
        `hazard_share`) and the income columns (`median_income`,
        `income_moe`, `income_topcoded`, `income_suppressed`). ZIPs with
        no Census match have missing hazard and income values.
    """
    cdi = pd.read_csv(f'{path}/cdi_nonrenewals.csv', dtype={'zip': str})
    acs = pd.read_csv(f'{path}/acs_income.csv', dtype={'zip': str})
    fhsz = pd.read_csv(f'{path}/fhsz_by_zip.csv', dtype={'zip': str})

    cdi['denominator'] = (cdi['Renewed'] + cdi['Insured-Initiated Nonrenewed']
                          + cdi['Insurer-Initiated Nonrenewed'])
    keep = cdi['denominator'] >= max(min_policies, 1)
    cdi['nonrenewal_rate'] = (cdi['Insurer-Initiated Nonrenewed']
                              / cdi['denominator']).where(keep)

    return (cdi.merge(fhsz, on='zip', how='left')
               .merge(acs, on='zip', how='left'))


def zip_level(panel):
    """One row per ZIP: pooled 2015-2021 rate = total insurer non-renewals / total denominator.
    
    Args:
        panel (pandas.DataFrame): Output of `load_panel`.

    Returns:
        pandas.DataFrame: One row per ZIP with columns `zip`,
        `insurer_nonrenewed`, `denominator`, `hazard_share`,
        `median_income` and `nonrenewal_rate`.
    """
    ok = panel[panel['nonrenewal_rate'].notna()]
    g = ok.groupby('zip').agg(
        insurer_nonrenewed=('Insurer-Initiated Nonrenewed', 'sum'),
        denominator=('denominator', 'sum'),
        hazard_share=('hazard_share', 'first'),
        median_income=('median_income', 'first'),
    )
    g['nonrenewal_rate'] = g['insurer_nonrenewed'] / g['denominator']
    return g.reset_index()


def add_groups(df, hazard_bins, hazard_labels, income_q=3):
    """Add hazard_bin (fixed edges) and income_group (quantiles) columns.
    
    Args:
        df (pandas.DataFrame): ZIP-level table with `hazard_share` and
            `median_income` (for example the output of `zip_level`).
        hazard_bins (list[float]): Bin edges for `hazard_share`.
        hazard_labels (list[str]): One label per bin, so `len(hazard_bins) - 1`
            labels.
        income_q (int): Number of income quantile groups. Default 3 gives
            Low / Mid / High, and 4 gives Q1 (lowest) to Q4 (highest). Any
            other value leaves the groups labeled with their intervals.

    Returns:
        pandas.DataFrame: A copy of `df` with the added columns
        `hazard_bin` and `income_group`. Rows missing hazard or income
        get a missing group.
    """
    df = df.copy()
    df['hazard_bin'] = pd.cut(df['hazard_share'], bins=hazard_bins,
                              labels=hazard_labels, include_lowest=True)
    names = {3: ['Low', 'Mid', 'High'], 4: ['Q1 (lowest)', 'Q2', 'Q3', 'Q4 (highest)']}
    df['income_group'] = pd.qcut(df['median_income'], q=income_q,
                                 labels=names.get(income_q))
    return df


# ---------- Graph 5 ----------
def plot_hazard_hist(fhsz, separate_zero=True, bins=20, ax=None):
    """Distribution of hazard_share across ZIPs.
    
    Args:
        fhsz (pandas.DataFrame): One row per ZIP with a `hazard_share`
            column (for example `fhsz_by_zip.csv`).
        separate_zero (bool): If True, draw ZIPs with a share of exactly 0 as
            their own orange bar left of the histogram, since they are a large
            group (601 ZIPs). If False, include them in the first bin.
        bins (int): Number of histogram bins between 0 and 1.
        ax (matplotlib.axes.Axes, optional): Axes to draw on. A new figure is
            created if omitted.

    Returns:
        matplotlib.axes.Axes: The axes with the plot.
    """
    ax = ax or plt.subplots()[1]
    s = fhsz['hazard_share'].dropna()
    if separate_zero:
        n0 = (s == 0).sum()
        ax.hist(s[s > 0], bins=bins, range=(0, 1), color='#4C72B0', edgecolor='white',
                label=f'hazard_share > 0 (n={len(s) - n0:,})')
        ax.bar(-0.04, n0, width=0.035, color='#DD8452',
               label=f'exactly 0 (n={n0:,})')
        ax.legend(frameon=False)
    else:
        ax.hist(s, bins=bins, range=(0, 1), color='#4C72B0', edgecolor='white')
    ax.xaxis.set_major_formatter(PCT)
    ax.set(title='Share of ZIP area in High/Very High fire hazard zones',
           xlabel='Hazard share (% of ZIP area)', ylabel='Number of ZIPs')
    return ax


# ---------- Graph 6 ----------
def plot_rate_vs_hazard(z, kind='scatter', log_y=False, ax=None):
    """Pooled non-renewal rate vs hazard share, one point per ZIP, with binned medians.
    
    A red line shows the median rate of ZIPs with a share of exactly 0 (drawn
    at x = 0), followed by the median within ten equal-width hazard bins above 0.

    Args:
        z (pandas.DataFrame): ZIP-level table with `hazard_share` and
            `nonrenewal_rate` (the output of `zip_level`). Rows missing
            either value are dropped.
        kind (str): `'scatter'` (default) draws one point per ZIP;
            `'hexbin'` draws a density plot with a ZIP-count colorbar.
        log_y (bool): If True, use a log y-axis. ZIPs with a rate of 0 cannot
            be shown on a log axis and are dropped.
        ax (matplotlib.axes.Axes, optional): Axes to draw on. A new figure is
            created if omitted.

    Returns:
        matplotlib.axes.Axes: The axes with the plot.

    """
    ax = ax or plt.subplots()[1]
    d = z.dropna(subset=['hazard_share', 'nonrenewal_rate'])
    y = d['nonrenewal_rate']
    if log_y:
        d = d[y > 0]; y = d['nonrenewal_rate']
    if kind == 'hexbin':
        hb = ax.hexbin(d['hazard_share'], y, gridsize=30, mincnt=1, cmap='Blues',
                       yscale='log' if log_y else 'linear')
        plt.colorbar(hb, ax=ax, label='ZIPs')
    else:
        ax.scatter(d['hazard_share'], y, s=10, alpha=0.35, color='#4C72B0', linewidths=0)
        if log_y:
            ax.set_yscale('log')
    # trend: median of the hazard_share == 0 ZIPs (at x=0), then of 10 equal-width bins above 0
    edges = np.linspace(0, 1, 11)
    mids = (edges[:-1] + edges[1:]) / 2
    pos = d[d['hazard_share'] > 0]
    med = pos.groupby(pd.cut(pos['hazard_share'], edges, include_lowest=True),
                      observed=False)['nonrenewal_rate'].median()
    x = np.r_[0, mids]
    y_med = np.r_[d.loc[d['hazard_share'] == 0, 'nonrenewal_rate'].median(), med.values]
    ax.plot(x, y_med, color='#C44E52', lw=2.5, marker='o', label='Median (0%, then per 10% bin)')
    ax.legend(frameon=False)
    ax.xaxis.set_major_formatter(PCT)
    if log_y:
        ax.set_yticks([0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2])
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
        ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    else:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
    ax.set(title='Non-renewal rate vs. fire hazard, by ZIP (2015-2021 pooled)',
           xlabel='Hazard share (% of ZIP area)', ylabel='Insurer-initiated non-renewal rate')
    return ax


# ---------- Graph 7 ----------
def plot_income_by_hazard(zg, ax=None):
    """Median income distribution within each hazard bin (confounding check).
    
    Args:
        zg (pandas.DataFrame): ZIP-level table from `add_groups`, with
            `hazard_bin` (categorical) and `median_income`. Rows missing
            either value are dropped.
        ax (matplotlib.axes.Axes, optional): Axes to draw on. A new figure is
            created if omitted.

    Returns:
        matplotlib.axes.Axes: The axes with the plot.

    """
    ax = ax or plt.subplots()[1]
    d = zg.dropna(subset=['hazard_bin', 'median_income'])
    cats = list(d['hazard_bin'].cat.categories)
    data = [d.loc[d['hazard_bin'] == c, 'median_income'] for c in cats]
    ax.boxplot(data, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='#A1C9F4'), medianprops=dict(color='#C44E52', lw=2))
    ax.set_xticks(range(1, len(cats) + 1), [f'{c}\n(n={len(x):,})' for c, x in zip(cats, data)])
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter('${x:,.0f}'))
    ax.set(title='Median household income by fire hazard level',
           xlabel='Hazard share', ylabel='Median household income (ZIP)')
    return ax


# ---------- Graph 8 ----------
def plot_rate_by_hazard_income(zg, stat='median', ax=None):
    """Grouped bars: non-renewal rate by hazard bin x income group.
    
    Args:
        zg (pandas.DataFrame): ZIP-level table from ``add_groups``, with
            `hazard_bin`, `income_group` and `nonrenewal_rate`. Rows
            missing any of them are dropped.
        stat (str): Summary of the rate within each cell, passed to
            `pivot_table` as `aggfunc`. Default `'median'`; `'mean'`
            also works.
        ax (matplotlib.axes.Axes, optional): Axes to draw on. A new figure is
            created if omitted.

    Returns:
        tuple: `(ax, t, n)`, where `ax` is the axes with the plot, `t` is
        the table of `stat` by hazard bin (rows) and income group (columns),
        and `n` is a table of the same shape with the number of ZIPs in each
        cell. Unlike the other plot functions, this returns three values.
    """
    ax = ax or plt.subplots()[1]
    d = zg.dropna(subset=['hazard_bin', 'income_group', 'nonrenewal_rate'])
    t = d.pivot_table(index='hazard_bin', columns='income_group', values='nonrenewal_rate',
                      aggfunc=stat, observed=False)
    n = d.pivot_table(index='hazard_bin', columns='income_group', values='nonrenewal_rate',
                      aggfunc='size', observed=False)
    colors = ['#C44E52', '#DD8452', '#55A868', '#4C72B0'][:t.shape[1]]
    t.plot.bar(ax=ax, rot=0, color=colors, width=0.8, edgecolor='white')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
    ax.legend(title='Income group', frameon=False)
    ax.set(title=f'{stat.capitalize()} non-renewal rate by hazard and income',
           xlabel='Hazard share', ylabel=f'{stat.capitalize()} non-renewal rate (ZIP, pooled)')
    return ax, t, n


# ---------- Graph 9 ----------
def plot_rate_map(z, scheme='continuous', k=5, path=PROCESSED, ax=None):
    """Choropleth of the pooled non-renewal rate by ZIP.

    scheme='continuous': one color ramp, capped at the 95th percentile so outliers don't wash it out.
    scheme='quantiles': k equal-count classes.
    ZIPs with no rate (no CDI match or too few policies) are drawn in gray.


     Args:
        z (pandas.DataFrame): ZIP-level table with `zip` and
            `nonrenewal_rate` (the output of `zip_level`).
        scheme (str): `'continuous'` (default) uses one color ramp capped at
            the 95th percentile of the rates, so a few extreme values do not
            wash out the rest. `'quantiles'` uses `k` equal-count classes.
        k (int): Number of classes when `scheme='quantiles'`. Ignored
            otherwise.
        path (str): Folder containing `ca_zcta_simplified.geojson`. Default
            `'data/02-processed'`.
        ax (matplotlib.axes.Axes, optional): Axes to draw on. A new 7 x 8 inch
            figure is created if omitted.

    Returns:
        matplotlib.axes.Axes: The axes with the map.
    """
    import geopandas as gpd
    from matplotlib.colors import BoundaryNorm, Normalize
    ax = ax or plt.subplots(figsize=(7, 8))[1]
    shapes = gpd.read_file(f'{path}/ca_zcta_simplified.geojson').to_crs(3310)
    g = shapes.merge(z[['zip', 'nonrenewal_rate']], on='zip', how='left')
    missing = g['nonrenewal_rate'].isna()
    g[missing].plot(ax=ax, color='#DDDDDD', linewidth=0)
    vals = g.loc[~missing, 'nonrenewal_rate']
    cmap = plt.get_cmap('YlOrRd')
    if scheme == 'quantiles':
        edges = np.quantile(vals, np.linspace(0, 1, k + 1))
        norm = BoundaryNorm(edges, cmap.N)
    else:
        norm = Normalize(vmin=0, vmax=vals.quantile(0.95))
    g[~missing].plot(ax=ax, column='nonrenewal_rate', cmap=cmap, norm=norm, linewidth=0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = plt.colorbar(sm, ax=ax, shrink=0.6, format=mtick.PercentFormatter(xmax=1, decimals=1),
                      extend='max' if scheme == 'continuous' else 'neither')
    cb.set_label('Insurer-initiated non-renewal rate (2015-2021 pooled)')
    ax.set_axis_off()
    ax.set_title('Non-renewal rate by ZIP code\n(gray = no data or under the policy minimum)')
    return ax
