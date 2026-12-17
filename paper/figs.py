"""Hình cho bài báo, hai ngôn ngữ: python figs.py en|vi"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

L = sys.argv[1]
HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
SNAP = str(HERE.parent / 'results' / '2026-12-17_cdbdb5b')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.linewidth': 0.8,
                     'axes.edgecolor': '#444', 'xtick.color': '#333', 'ytick.color': '#333',
                     'axes.labelcolor': '#222', 'savefig.dpi': 300})
INK, MUTED, GRID = '#222222', '#666666', '#E3E3E3'
C = {'real': '#7F7F7F', 'A0': '#0072B2', 'A6': '#D55E00', 'A1': '#0072B2', 'A3': '#009E73', 'A4': '#CC79A7'}
T = {
 'en': dict(
   boxes=['Real training\nimages, class c', 'Conditional\nStyleGAN2-ADA', 'Candidate pool\n⌈3·K_c⌉ images',
          'Near-copy\nfilter (NC)', 'Margin gate\nm_c ≥ 0', 'Selection rule\nK_c images', 'Classifier training\nreal + synthetic'],
   subs=['N_c images', 'snapshot = min KID\n(E_d features, train)', 'ψ = 1, fixed seeds', 'Inception-v3, τ = Q0.01',
         'encoder E_d', 'random / TMU / RDC', 'batch 4/4/4/4'],
   tiers=['Level 1: generator', 'Level 2: individual images', 'Level 3: subset'],
   forest_x='ΔAP (A6 − comparator), 95 % bootstrap CI', forest3_x='ΔAP (A3 − comparator), 95 % bootstrap CI',
   cmp3={'A0': 'vs A0 (random)', 'A1': 'vs A1 (TMU only)', 'A6': 'vs A6 (coverage of real images)'}, forest_t=['ISIC 2016', 'RSNA', 'PCam'],
   cmp={'A1': 'vs A1 (no RDC)', 'A3': 'vs A3 (coverage of pool)', 'A4': 'vs A4 (max margin)'},
   bins_x='Quintile of real positive margins (low → high)', bins_y='Share of images',
   real='Real (train)', sel='selected', tv='TV'),
 'vi': dict(
   boxes=['Ảnh thật train\nlớp c', 'StyleGAN2-ADA\ncó điều kiện', 'Pool ứng viên\n⌈3·K_c⌉ ảnh',
          'Lọc gần trùng\n(NC)', 'Cổng margin\nm_c ≥ 0', 'Luật chọn\nK_c ảnh', 'Huấn luyện\nclassifier'],
   subs=['N_c ảnh', 'snapshot = KID nhỏ nhất\n(đặc trưng E_d, train)', 'ψ = 1, seed cố định',
         'Inception-v3, τ = Q0,01', 'bộ mã hoá E_d', 'ngẫu nhiên / TMU / RDC', 'thật + sinh, batch 4/4/4/4'],
   tiers=['Tầng 1: bộ sinh', 'Tầng 2: từng ảnh', 'Tầng 3: tập con'],
   forest_x='ΔAP (A6 − đối chứng), CI 95 % bootstrap', forest3_x='ΔAP (A3 − đối chứng), CI 95 % bootstrap',
   cmp3={'A0': 'so với A0 (ngẫu nhiên)', 'A1': 'so với A1 (chỉ TMU)', 'A6': 'so với A6 (phủ ảnh thật)'}, forest_t=['ISIC 2016', 'RSNA', 'PCam'],
   cmp={'A1': 'so với A1 (bỏ RDC)', 'A3': 'so với A3 (phủ pool)', 'A4': 'so với A4 (max margin)'},
   bins_x='Ngũ phân vị margin ảnh thật lớp dương (thấp → cao)', bins_y='Tỉ lệ ảnh',
   real='Ảnh thật (train)', sel='chọn', tv='TV'),
}[L]
dec = (lambda s: s.replace('.', ',')) if L == 'vi' else (lambda s: s)

# ---------- Hình 1: quy trình (hai hàng, màu theo tầng lọc) ----------
TIER = {0: ('#F2F2F2', '#7F7F7F'), 1: ('#DCE6F4', '#2F5597'), 2: ('#FBE5D3', '#B5651D'), 3: ('#DDEFE3', '#2E7D4F')}
tier_of = [0, 1, 1, 2, 2, 3, 0]
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.axis('off')
w, h, gx = 0.205, 0.30, 0.06
pos = [(0, 0.62), (1, 0.62), (2, 0.62), (3, 0.62), (3, 0.14), (2, 0.14), (1, 0.14)]
xy = [(c * (w + gx), y) for c, y in pos]
for i, (x, y) in enumerate(xy):
    fc, ec = TIER[tier_of[i]]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.006,rounding_size=0.02', fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h * 0.66, T['boxes'][i],
            ha='center', va='center', fontsize=7.8, color=INK, fontweight='bold', linespacing=1.1)
    ax.text(x + w / 2, y + h * 0.24, T['subs'][i], ha='center', va='center', fontsize=6.5, color='#555555',
            linespacing=1.1)
ar = dict(arrowstyle='-|>', lw=1.0, color='#444444', mutation_scale=9)
for i in range(3):
    ax.annotate('', xy=(xy[i + 1][0] - 0.004, 0.62 + h / 2), xytext=(xy[i][0] + w + 0.004, 0.62 + h / 2), arrowprops=ar)
ax.annotate('', xy=(xy[4][0] + w / 2, 0.14 + h + 0.006), xytext=(xy[3][0] + w / 2, 0.62 - 0.006), arrowprops=ar)
for i in (4, 5):
    ax.annotate('', xy=(xy[i + 1][0] + w + 0.004, 0.14 + h / 2), xytext=(xy[i][0] - 0.004, 0.14 + h / 2), arrowprops=ar)
from matplotlib.patches import Patch
hs = [Patch(fc=TIER[t][0], ec=TIER[t][1], label=T['tiers'][t - 1]) for t in (1, 2, 3)]
ax.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 0.06), ncol=3, frameon=False, fontsize=7.8,
          handlelength=1.6, borderaxespad=0, columnspacing=2.0)
ax.set_xlim(-0.01, 4 * (w + gx) - gx + 0.01); ax.set_ylim(0.0, 0.95)
fig.savefig(FIG / f'fig1_pipeline_{L}.png', bbox_inches='tight', pad_inches=0.03); plt.close(fig)

# ---------- Hình 2: forest plot RQ ----------
b = pd.read_csv(f'{SNAP}/paired_bootstrap.csv')
b = b[(b.metric == 'ap') & (b.family == 'primary_rq')].copy()
b['o'] = b.comparison.str.extract(r'vs (A\d)')[0]
MOD = [('ResNet50', 'ResNet50'), ('ConvNeXtTiny', 'ConvNeXt-T'), ('SwinT', 'Swin-T')]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for k, ds in enumerate(['ISIC', 'RSNA', 'PCam']):
    ax = axs[k]; yt, yl = [], []
    for i, (m, ml) in enumerate(MOD):
        for j, o in enumerate(['A1', 'A3', 'A4']):
            r = b[(b.dataset == ds) & (b.model == m) & (b.o == o)].iloc[0]
            y = -(i * 4 + j)
            ax.plot([r.ci_low, r.ci_high], [y, y], color=C[o], lw=1.4, solid_capstyle='round')
            ax.plot(r.delta, y, 'o', ms=4.2, color=C[o], mec='white', mew=0.6, zorder=3)
        yt.append(-(i * 4 + 1)); yl.append(ml)
    ax.axvline(0, color='#555', lw=0.8, ls=(0, (3, 2)))
    ax.set_title(T['forest_t'][k], fontsize=9, color=INK, fontweight='bold')
    ax.set_yticks(yt); ax.set_yticklabels(yl)
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
    lim = max(abs(b[b.dataset == ds][['ci_low', 'ci_high']].values).max(), 0.01) * 1.1
    ax.set_xlim(-lim, lim)
    nd = 2 if lim > 0.03 else 3
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, symmetric=True))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, nd=nd: dec(f'{v:+.{nd}f}') if abs(v) > 1e-12 else '0'))
    ax.tick_params(axis='x', labelsize=7.5)
fig.supxlabel(T['forest_x'], fontsize=8.5, y=0.16)
hs = [plt.Line2D([], [], color=C[o], marker='o', lw=1.4, ms=4.5, label=T['cmp'][o]) for o in ['A1', 'A3', 'A4']]
fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(FIG / f'fig2_forest_{L}.png', bbox_inches='tight', pad_inches=0.03); plt.close(fig)

# ---------- Hình 2 (bài TMU-PC): A3 làm trục, CI mô tả §5.4ab ----------
C3 = {'A0': '#0072B2', 'A1': '#CC79A7', 'A6': '#D55E00'}
b3 = pd.read_csv(f'{SNAP}/a3_axis_ci.csv')
b3['o'] = b3.comparison.str.extract(r'vs (A\d)')[0]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for k, ds in enumerate(['ISIC', 'RSNA', 'PCam']):
    ax = axs[k]; yt, yl = [], []
    for i, (m, ml) in enumerate(MOD):
        for j, o in enumerate(['A0', 'A1', 'A6']):
            r = b3[(b3.dataset == ds) & (b3.model == m) & (b3.o == o)].iloc[0]
            y = -(i * 4 + j)
            ax.plot([r.ci_low, r.ci_high], [y, y], color=C3[o], lw=1.4, solid_capstyle='round')
            ax.plot(r.delta, y, 'o', ms=4.2, color=C3[o], mec='white', mew=0.6, zorder=3)
        yt.append(-(i * 4 + 1)); yl.append(ml)
    ax.axvline(0, color='#555', lw=0.8, ls=(0, (3, 2)))
    ax.set_title(T['forest_t'][k], fontsize=9, color=INK, fontweight='bold')
    ax.set_yticks(yt); ax.set_yticklabels(yl)
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
    lim = max(abs(b3[b3.dataset == ds][['ci_low', 'ci_high']].values).max(), 0.01) * 1.1
    ax.set_xlim(-lim, lim)
    nd = 2 if lim > 0.03 else 3
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, symmetric=True))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, nd=nd: dec(f'{v:+.{nd}f}') if abs(v) > 1e-12 else '0'))
    ax.tick_params(axis='x', labelsize=7.5)
fig.supxlabel(T['forest3_x'], fontsize=8.5, y=0.16)
hs = [plt.Line2D([], [], color=C3[o], marker='o', lw=1.4, ms=4.5, label=T['cmp3'][o]) for o in ['A0', 'A1', 'A6']]
fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(FIG / f'fig2_forest_a3_{L}.png', bbox_inches='tight', pad_inches=0.03); plt.close(fig)

# ---------- Hình 3: phân bố margin theo ngũ phân vị ----------
mb = pd.read_csv(f'{SNAP}/margin_bins.csv')
pos = mb[mb['class'].isin(['malignant', 'positive'])]
sets = [('real', T['real'], C['real']), ('A0_random', f"A0 {T['sel']}", C['A0']), ('A3_tmu_poolcov', f"A3 {T['sel']}", C['A3']), ('A6_dass_rc', f"A6 {T['sel']}", C['A6'])]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), sharey=True)
x = np.arange(5); bw = 0.21
for k, ds in enumerate(['ISIC', 'RSNA', 'PCam']):
    ax = axs[k]
    for j, (sname, lab, col) in enumerate(sets):
        r = pos[(pos.dataset == ds) & (pos.set == sname)].iloc[0]
        v = [r[f'bin{i}'] for i in range(1, 6)]
        lbl = lab if sname == 'real' else f"{lab} ({T['tv']} {dec(f'{r.tv_to_real:.2f}')})"
        ax.bar(x + (j - 1.5) * bw, v, bw - 0.03, color=col, label=lbl, zorder=2)
    ax.set_title(T['forest_t'][k], fontsize=9, color=INK, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=6.6, frameon=False, loc='upper left', handlelength=1.0)
    ax.set_ylim(0, 1.0)
axs[0].set_ylabel(T['bins_y'])
fig.supxlabel(T['bins_x'], fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG / f'fig3_margin_{L}.png', bbox_inches='tight', pad_inches=0.03); plt.close(fig)
print('ok', L)
