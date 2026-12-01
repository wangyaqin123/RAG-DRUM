"""图 2 复现：在 DRUM / LSTM-p / LSTM-d 基础上加入 RAG-DRUM-B（v5，w=0）。

数据源：
  - DRUM（DDIM，同口径）：DRUM_results_full531/crps_top/DRUM_DDIM_top{n}.csv
  - LSTM-p / LSTM-d（论文）：plot_data/CRPS/LSTM_{p,d}_top{n}.csv
  - RAG-DRUM-B：rag_results_v5_full_w0/RAG-DRUM-B_top{n}.csv
  - 事件曲线：rag_results_v5_events/npy/{basin:08d}/{predict,true}.npy

用法：
  python plot_figure2_rag.py            # 全部子图
  python plot_figure2_rag.py --only a b # 只画 2a/2b
"""
import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.path import Path
import geopandas as gpd
import torch

PERCENTS = [10, 5, 2, 1, 0.5, 0.2, 0.1]
MODELS = ['drum', 'p', 'd', 'rag']
COLORS = {'drum': '#E94560', 'p': '#0066CC', 'd': '#16A085', 'rag': '#7E2F8E'}
LEGENDS = {'drum': 'DRUM', 'p': 'LSTM-p', 'd': 'LSTM-d', 'rag': 'RAG-DRUM'}
FIG_DIR = 'Figure_2'

# 图 2c-j 的事件窗口（沿用 plot_figure2.ipynb）
EVENTS = [
    ('11473900', '1996-12-23', '1997-01-07'),
    ('10336660', '1996-12-23', '1997-01-07'),
    ('14182500', '1999-11-19', '1999-11-29'),
    ('14138800', '1999-11-19', '1999-11-29'),
    ('02112360', '2004-09-02', '2004-09-12'),
    ('03237500', '1997-02-24', '1997-03-06'),
    ('14400000', '1996-11-13', '1996-11-23'),
    ('02064000', '1996-08-31', '1996-09-10'),
]
HIGHLIGHT_BASINS = [int(b) for b, _, _ in EVENTS]
START_DATE = '1996-06-26'  # notebook 的日期轴起点（RAG 与 DRUM 索引 0 已对齐）

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['axes.unicode_minus'] = False


def read_crps(model, n):
    if model == 'drum':
        f = f'DRUM_results_full531/crps_top/DRUM_DDIM_top{n}.csv'
    elif model == 'rag':
        f = f'rag_results_v5_full_w0/RAG-DRUM-B_top{n}.csv'
    else:
        f = f'plot_data/CRPS/LSTM_{model}_top{n}.csv'
    return pd.read_csv(f)


def figure_2a():
    positions = np.arange(len(PERCENTS))
    width, gap = 0.15, 0.05
    fig, ax = plt.subplots(figsize=(15, 7))
    for i, m in enumerate(MODELS):
        data = [read_crps(m, n)['CRPS'].values for n in PERCENTS]
        ax.boxplot(data, positions=positions + i * (width + gap), widths=width,
                   patch_artist=True, showfliers=False, whis=1.5,
                   medianprops={'color': COLORS[m], 'linewidth': 2},
                   boxprops={'facecolor': COLORS[m], 'edgecolor': 'none', 'alpha': 0.6},
                   whiskerprops={'color': COLORS[m], 'linewidth': 2, 'alpha': 0.6},
                   capprops={'visible': False})
    ax.set_xlabel('Top percentiles of peak flow (%)')
    ax.set_ylabel('CRPS (mm/day)')
    ax.set_xticks(positions + 1.5 * (width + gap))
    ax.set_xticklabels(PERCENTS)
    ax.grid(axis='y', which='both', ls='-', alpha=0.2)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=COLORS[m], ec='none', alpha=0.6) for m in MODELS],
              [LEGENDS[m] for m in MODELS], loc='upper left', frameon=False, ncol=2)
    plt.tight_layout()
    fig.savefig(f'{FIG_DIR}/Figure_2a_CRPS_comparison_boxplot.jpg', dpi=600, bbox_inches='tight')
    plt.close(fig)


def figure_2b(other='p', tag=None):
    """ΔCRPS 空间分布 + 直方图。other: 与 DRUM 对比的模型（默认 p，可改 rag）。"""
    us = gpd.read_file('plot_data/shp/US.shp')
    gdf = gpd.read_file('plot_data/shp/basin_671_1984.shp')
    with open('plot_data/basin_list.txt') as f:
        bl = [int(x.strip()) for x in f.read().splitlines()]
    gdf = gdf[gdf['hru_id'].isin(bl)].copy()
    gdf = gpd.GeoDataFrame(gdf, geometry=gpd.points_from_xy(gdf['lon_cen'], gdf['lat_cen']),
                           crs='EPSG:4326')

    a = read_crps(other, 0.1).astype({'Basin': int})
    d = read_crps('drum', 0.1).astype({'Basin': int})
    m = a.merge(d, on='Basin', suffixes=('_a', '_drum'))
    m['deltaCRPS'] = m['CRPS_a'] - m['CRPS_drum']
    m['deltaCRPS_truncated'] = m['deltaCRPS'].clip(-10, 10)
    mg = gdf.merge(m, left_on='hru_id', right_on='Basin').sort_values('deltaCRPS_truncated')

    print(f'\n[{LEGENDS[other]} vs DRUM] 总流域 {len(m)}, '
          f'Δ>0(DRUM优) {(m.deltaCRPS > 0).mean():.2%}, Δ<0 {(m.deltaCRPS < 0).mean():.2%}, '
          f'均值 {m.deltaCRPS.mean():.4f}, 中位 {m.deltaCRPS.median():.4f}')

    fig, ax = plt.subplots(figsize=(18, 16))
    us.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=0.5)
    sc = ax.scatter(mg.geometry.x, mg.geometry.y, c=mg['deltaCRPS_truncated'], s=180,
                    vmin=-10, vmax=10, cmap='RdBu', edgecolors='gray', linewidth=0.75)
    hg = mg[mg['hru_id'].isin(HIGHLIGHT_BASINS)]
    verts = [(0, -1), (0.6, 0), (0, 1), (-0.6, 0), (0, -1)]
    codes = [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
    ax.scatter(hg.geometry.x, hg.geometry.y, c=hg['deltaCRPS_truncated'], s=400,
               marker=Path(verts, codes), edgecolor='red', linewidth=2.5, zorder=5,
               cmap='RdBu', vmin=-10, vmax=10)
    ax.set_facecolor('white')
    ax.set_xlim(-126, -65)
    ax.set_ylim(24, 50)
    cbar = fig.colorbar(sc, ax=ax, orientation='horizontal', pad=0.12, aspect=40, shrink=0.65)
    cbar.set_label(r'$\Delta$CRPS (mm/day)')
    cbar.set_ticks([-10, -5, 0, 5, 10])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    hax = fig.add_axes([0.21, 0.29, 0.15, 0.15])
    hax.hist(mg['deltaCRPS_truncated'], bins=np.linspace(-10, 10, 21),
             color='#4682B4', edgecolor='black', alpha=0.75)
    hax.set_xlabel(r'$\Delta$CRPS (mm/day)')
    hax.set_ylabel('Number of basins')
    hax.set_xlim(-10, 10)
    hax.set_xticks(np.arange(-10, 11, 5))
    hax.spines['right'].set_visible(False)
    hax.spines['top'].set_visible(False)
    hax.axvline(0, color='red', linestyle=(0, (5, 3)), linewidth=1.5)

    name = f'Figure_2b_Spatial_delta_CRPS_{LEGENDS[other]}.jpg' if tag is None else tag
    fig.savefig(os.path.join(FIG_DIR, name), dpi=600, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def crps_empirical(truth, ensemble):
    """truth [T], ensemble [S,T] -> 逐日 CRPS [T]。"""
    y = torch.as_tensor(np.asarray(truth), dtype=torch.float64)
    e = torch.sort(torch.as_tensor(np.asarray(ensemble), dtype=torch.float64), dim=0).values
    n = e.shape[0]
    ans = torch.clamp(e[0] - y, min=0)
    for i in range(n - 1):
        x0, x1 = e[i], e[i + 1]
        cdf = (i + 1) / n
        ans = ans + torch.where(y < x0, (x1 - x0) * (cdf - 1) ** 2, 0.)
        ans = ans + torch.where((y >= x0) & (y <= x1),
                                (y - x0) * cdf ** 2 + (x1 - y) * (cdf - 1) ** 2, 0.)
        ans = ans + torch.where(y > x1, (x1 - x0) * cdf ** 2, 0.)
    return ans + torch.clamp(y - e[-1], min=0)


def _slice(series, start_index, end_index):
    return series[start_index:end_index]


def plot_event(basin_id, start_plot_date, end_plot_date, confidence_interval=0.95):
    basin_padded = basin_id.zfill(8)
    start = datetime.strptime(START_DATE, '%Y-%m-%d')
    dates = [start + timedelta(days=i) for i in range(4000)]
    lo = next(i for i, d in enumerate(dates) if d >= datetime.strptime(start_plot_date, '%Y-%m-%d'))
    hi = next(i for i, d in enumerate(dates) if d > datetime.strptime(end_plot_date, '%Y-%m-%d'))
    dts = dates[lo:hi]

    drum_true = np.load(f'plot_data/results_nowcasting/DRUM/{basin_id}/true.npy')
    drum_pred = np.load(f'plot_data/results_nowcasting/DRUM/{basin_id}/predict.npy')  # [T,S]
    aldm = np.load(f'plot_data/results_nowcasting/LSTM-p/{basin_padded}/sample.npy')  # [S,T]
    lstm = pd.read_csv('plot_data/results_nowcasting/LSTM-d/all_results.csv', dtype={'Basin': str})
    lstm = lstm[lstm['Basin'].astype(int) == int(basin_id)]
    rag_true = np.load(f'rag_results_v5_events/npy/{basin_padded}/true.npy')
    rag_pred = np.load(f'rag_results_v5_events/npy/{basin_padded}/predict.npy')  # [T,S]

    obs = _slice(drum_true, lo, hi)
    ens = {
        'drum': _slice(drum_pred, lo, hi).T,                 # [S,T]
        'p': aldm[:, lo:hi],                                # [S,T]
        'rag': _slice(rag_pred, lo, hi).T,                    # [S,T]
    }
    point = {'d': _slice(lstm['y_pred'].values, lo, hi)}
    obs_rag = _slice(rag_true, lo, hi)
    if not np.allclose(obs, obs_rag[:len(obs)], atol=1e-4):
        print(f'  [warn] {basin_id} 观测序列与 DRUM 未对齐')

    q_lo, q_hi = (1 - confidence_interval) / 2 * 100, (1 + confidence_interval) / 2 * 100
    crps = {m: float(crps_empirical(obs, ens[m]).mean()) for m in ens}

    fig, ax = plt.subplots(figsize=(5, 4), dpi=600)
    for m, alpha in [('p', 0.25), ('drum', 0.45), ('rag', 0.30)]:
        lo_q, hi_q = np.percentile(ens[m], [q_lo, q_hi], axis=0)
        ax.fill_between(dts, lo_q, hi_q, color=COLORS[m], alpha=alpha, edgecolor='none')
        ax.plot(dts, ens[m].mean(axis=0), color=COLORS[m], linewidth=2)
    ax.plot(dts, obs, color='#000000', linewidth=2)
    ax.plot(dts, point['d'], color=COLORS['d'], linewidth=2)
    ax.set_ylabel('Streamflow (mm/day)')
    interval = max(1, (dts[-1] - dts[0]).days // 2)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    y_max = max(np.max(obs), *[np.max(np.percentile(ens[m], q_hi, axis=0)) for m in ens],
                np.max(point['d']))
    y_min = min(np.min(obs), *[np.min(np.percentile(ens[m], q_lo, axis=0)) for m in ens],
                np.min(point['d']))
    ax.set_ylim(y_min - 0.05 * (y_max - y_min), y_max + 0.05 * (y_max - y_min))
    txt = 'CRPS\n' + '\n'.join(f'{LEGENDS[m]}: {crps[m]:.2f}' for m in ['drum', 'p', 'rag'])
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=14, verticalalignment='top')
    plt.tight_layout()
    fig.savefig(f'{FIG_DIR}/Figure_2c_{basin_id}.jpg', dpi=600, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f'  {basin_id}: ' + ', '.join(f'{LEGENDS[m]}={crps[m]:.3f}' for m in crps))


def create_legend():
    fig = plt.figure(figsize=(10, 2), dpi=600)
    ax = fig.add_subplot(111)
    ax.axis('off')
    handles, labels = [], []
    for key, lab in [('obs', 'Observation'), ('d', 'LSTM-d'), ('drum', 'DRUM'),
                     ('p', 'LSTM-p'), ('rag', 'RAG-DRUM')]:
        c = '#000000' if key == 'obs' else COLORS[key]
        handles.append(ax.plot([], [], color=c, linewidth=2)[0])
        labels.append(lab)
    for m, alpha in [('drum', 0.45), ('p', 0.25), ('rag', 0.30)]:
        handles.append(plt.Rectangle((0, 0), 1, 1, fc=COLORS[m], alpha=alpha))
        labels.append(f'{LEGENDS[m]} 95% PI')
    ax.legend(handles, labels, loc='center', ncol=4, frameon=False, labelspacing=1)
    fig.savefig(f'{FIG_DIR}/Figure_2c_legend.jpg', dpi=600, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=['a', 'b', 'c'], help='a/b/c 子集')
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    if 'a' in args.only:
        figure_2a()
        print('2a done')
    if 'b' in args.only:
        figure_2b('p')
        figure_2b('rag')
        print('2b done')
    if 'c' in args.only:
        for b, s, e in EVENTS:
            plot_event(b, s, e)
        create_legend()
        print('2c-j done')


if __name__ == '__main__':
    main()
