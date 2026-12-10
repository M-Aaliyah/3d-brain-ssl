#!/usr/bin/env python3
"""Generate PDF and/or PNG figures from significance_tests.py outputs.

Install in src/visualisation/, with significance_tests.py in src/inference/.
Plots supporting significance annotations are saved with and without significance asterisks.
Use --format pdf, --format png or --format both (default).
"""

import argparse, sys
from shutil import copyfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / 'src' / 'inference'))
from significance_tests import BRAIN, HEART, METHODS, METRICS, brain_path, heart_path, frozen_path
from matplotlib.ticker import NullLocator, NullFormatter, MaxNLocator

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'legend.fontsize': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.dpi': 300,
    'hatch.linewidth': 0.9
})

# Architecture determines colour; SSL objective determines marker, line and hatch.
ARCH_COLORS = {
    'unet_b': '#0072B2',       # blue
    'vit_tiny': '#009E73',     # green
    'mmunetvae': '#8C56A8',    # purple
    'nnunet': '#555555'        # grey reference
}
OBJECTIVE_MARKERS = {
    'scratch': 'D', 'amaes': 's', 'voco': 'o',
    'fomo2jomo': '^', 'jepa': 'P', 'nnunet': 'X'
}
OBJECTIVE_LINES = {
    'scratch': '--', 'amaes': '-.', 'voco': '-',
    'fomo2jomo': '-', 'jepa': ':', 'nnunet': ':'
}
OBJECTIVE_HATCHES = {
    'scratch': '', 'amaes': '//', 'voco': '',
    'fomo2jomo': 'xx', 'jepa': '++', 'nnunet': ''
}
# Opaque tints distinguish objectives even in PDF viewers that omit hatches.
# The base hue still identifies the architecture.
OBJECTIVE_FILL_STRENGTH = {
    'scratch': 0.0, 'amaes': 0.32, 'voco': 0.78,
    'fomo2jomo': 0.58, 'jepa': 0.32, 'nnunet': 0.40
}

def bar_facecolor(color, objective):
    rgb = np.asarray(matplotlib.colors.to_rgb(color))
    strength = OBJECTIVE_FILL_STRENGTH[objective]
    return tuple(1.0 - strength * (1.0 - rgb))
STYLE_LABELS = {
    ('unet_b', 'scratch'): 'UNet-B scratch',
    ('unet_b', 'amaes'): 'AMAES–UNet-B',
    ('unet_b', 'voco'): 'VoCo–UNet-B',
    ('mmunetvae', 'scratch'): 'MultiModalUNetVAE scratch',
    ('mmunetvae', 'fomo2jomo'): 'FOMO2JOMO-MMUNet',
    ('vit_tiny', 'scratch'): 'ViT-Tiny scratch',
    ('vit_tiny', 'voco'): 'VoCo–ViT-Tiny',
    ('vit_tiny', 'jepa'): 'Neuro-JEPA–ViT-Tiny',
    ('nnunet', 'nnunet'): 'nnU-Net'
}
STYLE = {
    (a, m): (label, ARCH_COLORS[a], OBJECTIVE_MARKERS[m])
    for (a, m), label in STYLE_LABELS.items()
}
# Used only for label-efficiency plots: keep architecture-matched series adjacent.
CURVE_BRAIN = [
    ('unet_b', 'scratch'), ('unet_b', 'amaes'), ('unet_b', 'voco'),
    ('vit_tiny', 'scratch'), ('vit_tiny', 'voco'), ('vit_tiny', 'jepa'),
    ('mmunetvae', 'scratch'), ('mmunetvae', 'fomo2jomo'),
    ('nnunet', 'nnunet')
]
CARE_STRUCTURES = ['MYO', 'LA', 'LV', 'RA', 'RV', 'AO', 'PA']


ALL_BRAIN = [
    ('nnunet', 'nnunet'),
    ('unet_b', 'scratch'),
    ('unet_b', 'amaes'),
    ('unet_b', 'voco'),
    ('mmunetvae', 'scratch'),
    ('mmunetvae', 'fomo2jomo'),
    ('vit_tiny', 'scratch'),
    ('vit_tiny', 'voco'),
    ('vit_tiny', 'jepa')
]
ALL_HEART = [('nnunet', 'nnunet'), ('unet_b', 'scratch'), ('unet_b', 'amaes'), ('unet_b', 'voco')]

NAMES = {
    'Legacy_Dice': 'Voxel-wise Dice',
    'Legacy_HD95': 'Voxel-wise HD95',
    'LesionWise_Score_Dice': 'Lesion-wise Dice',
    'LesionWise_Score_HD95': 'Lesion-wise HD95',
    'Dice': 'Dice',
    'HD95': 'HD95'
}


class Figures:
    def __init__(self, stats, out, absolute_stars=False, region='Macro', formats=('pdf', 'png')):
        self.absolute_stars = absolute_stars
        self.formats = tuple(formats)
        self.region = region
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tests = pd.read_csv(stats / 'all_tests.csv').query("region == @region")
        self.scores = pd.read_csv(stats / 'model_scores.csv').query("region == @region")

    def save(self, fig, name, *, star_variants=False, legacy_stars=False):
        """Save explicit variants and retain a stable legacy filename.

        Only significance annotations are hidden; values, intervals, markers
        and statistical decisions are identical in the two versions.
        """
        try:
            if not star_variants:
                for ext in self.formats:
                    fig.savefig(self.out / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.08)
                return

            stars = [artist for ax in fig.axes for artist in ax.texts
                     if isinstance(artist, Annotation) and artist.get_text() == '*']
            for visible, suffix in [(True, 'with_asterisks'), (False, 'no_asterisks')]:
                for artist in stars:
                    artist.set_visible(visible)
                for ext in self.formats:
                    fig.savefig(self.out / f'{name}_{suffix}.{ext}',
                                bbox_inches='tight', pad_inches=0.08)

            # Old LaTeX paths remain valid, independent of CLI options.
            suffix = 'with_asterisks' if legacy_stars else 'no_asterisks'
            for ext in self.formats:
                copyfile(self.out / f'{name}_{suffix}.{ext}',
                         self.out / f'{name}.{ext}')
        finally:
            plt.close(fig)

    @staticmethod
    def row(frame, **where):
        for k, v in where.items():
            frame = frame[frame[k] == v]
        if len(frame) != 1:
            raise ValueError(f'Expected one row for {where}, got {len(frame)}')
        return frame.iloc[0]

    def score(self, ds, p, metric):
        return self.row(self.scores, dataset=ds, path=p, metric=metric)

    def test(self, ds, metric, family, budget, **kw):
        return self.row(self.tests, dataset=ds, metric=metric, family=family, budget=budget, **kw)

    @staticmethod
    def path(ds, key, n):
        a, m = key
        return brain_path(a, m, n) if ds == 'BraTS' else heart_path(m, n)

    @staticmethod
    def xlabel(metric, gain):
        if gain:
            return 'HD95 reduction (mm)' if 'HD95' in metric else 'Dice gain'
        return NAMES[metric] + (' (mm)' if 'HD95' in metric else '')

    def panels(self, metrics, forest=False):
        fig, axs = plt.subplots(
            len(metrics) // 2,
            2,
            figsize=(10.4 if forest else 9.4, 5.6 if len(metrics) == 4 else 3.2),
            squeeze=False
        )
        return (fig, axs.ravel())

    def forest(self, family, name, labels, queries, budget=660, one_row=False):
        if one_row:
            fig, axs = plt.subplots(1, 4, figsize=(11.5, 2.75 if len(labels) > 3 else 2.35))
        else:
            fig, axs = self.panels(METRICS, True)
        for i, (ax, metric) in enumerate(zip(axs, METRICS)):
            ax.axvline(0, color='0.45', ls='--', lw=0.8, zorder=0)
            rows = [self.test('BraTS', metric, family, budget, **q) for q in queries]
            for j, r in enumerate(rows):
                color = '#0072B2' if r.mean_gain >= 0 else '#D55E00'
                ax.hlines(j, r.ci_low, r.ci_high, color=color, lw=1.4)
                ax.plot([r.ci_low, r.ci_high], [j, j], '|', color=color, ms=5)
                ax.plot(r.mean_gain, j, 'o', color=color, ms=5)
                if r.significant:
                    ax.annotate(
                        '*',
                        (r.ci_high, j),
                        xytext=(4, 0),
                        textcoords='offset points',
                        va='center',
                        fontsize=13,
                        fontweight='bold'
                    )
            show_labels = (i == 0) if one_row else (i % 2 == 0)
            ax.set_yticks(range(len(labels)), labels if show_labels else [''] * len(labels))
            ax.invert_yaxis()
            if one_row:
                ax.set_ylim(len(labels) - 0.5, -0.5)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.tick_params(axis='both', labelsize=9)
                ax.tick_params(axis='y', length=0 if not show_labels else 3)
            ax.set_title(f'({chr(97 + i)}) {NAMES[metric]}', loc='left', fontweight='bold')
            ax.set_xlabel(self.xlabel(metric, True))
            ax.grid(axis='x', alpha=0.18)
            ax.margins(x=0.16, y=0.15)

        fig.tight_layout(w_pad=0.9 if one_row else 1.4, h_pad=1.8)
        self.save(fig, name, star_variants=True, legacy_stars=True)

    def full_absolute(self, name='fig2_brats_full_absolute'):
        """Full-data table replacement, including the supervised reference."""
        fig, axs = plt.subplots(2, 2, figsize=(10.4, 6.9))
        for i, (ax, metric) in enumerate(zip(axs.ravel(), METRICS)):
            for j, key in enumerate(ALL_BRAIN):
                a, m = key
                label, color, marker = STYLE[key]
                path = brain_path(a, m, 660)
                r = self.score('BraTS', path, metric)
                ax.hlines(j, r.ci_low, r.ci_high, color=color, lw=1.3)
                ax.plot([r.ci_low, r.ci_high], [j, j], '|', color=color, ms=5)
                ax.plot(
                    r['mean'],
                    j,
                    marker=marker,
                    color=color,
                    ms=5,
                    linestyle='none',
                    mfc='white' if m == 'scratch' else color
                )
                if m not in ('scratch', 'nnunet') and self.test(
                    'BraTS',
                    metric,
                    'matched_scratch',
                    660,
                    path_A=path
                ).significant:
                    ax.annotate(
                        '*',
                        (r.ci_high, j),
                        xytext=(4, 0),
                        textcoords='offset points',
                        va='center',
                        fontsize=12,
                        fontweight='bold'
                    )
            ax.set_yticks(
                range(len(ALL_BRAIN)),
                [STYLE[k][0] for k in ALL_BRAIN] if i % 2 == 0 else [''] * len(ALL_BRAIN)
            )
            ax.invert_yaxis()
            ax.margins(x=0.18, y=0.08)
            ax.grid(axis='x', alpha=0.18)
            ax.set_xlabel(self.xlabel(metric, False))
            ax.set_title(f'({chr(97 + i)}) {NAMES[metric]}', loc='left', fontweight='bold')

        fig.tight_layout(w_pad=1.4, h_pad=1.8)
        self.save(fig, name, star_variants=True, legacy_stars=True)

    @staticmethod
    def efficiency_spec(ds, gain):
        brain = ds == 'BraTS'
        metrics = METRICS if brain else ['Dice', 'HD95']
        budgets = sorted(BRAIN if brain else HEART)
        ordered = CURVE_BRAIN if brain else [
            ('unet_b', 'scratch'), ('unet_b', 'amaes'),
            ('unet_b', 'voco'), ('nnunet', 'nnunet')
        ]
        keys = [k for k in ordered if k[1] not in ('scratch', 'nnunet')] if gain else ordered
        return brain, metrics, budgets, keys

    def efficiency_values(self, ds, key, metric, budgets, gain):
        a, m = key
        vals, lows, highs, sig = [], [], [], []
        for n in budgets:
            path = self.path(ds, key, n)
            t = self.test(ds, metric, 'matched_scratch', n, path_A=path) \
                if m not in ('scratch', 'nnunet') else None
            r = t if gain else self.score(ds, path, metric)
            vals.append(r.mean_gain if gain else r['mean'])
            lows.append(r.ci_low)
            highs.append(r.ci_high)
            sig.append(bool(t.significant) if t is not None else False)
        return tuple(np.asarray(v) for v in (vals, lows, highs, sig))

    @staticmethod
    def significance_marks(ax, xs, highs, sig, color):
        for xp, yp, is_sig in zip(xs, highs, sig):
            if is_sig:
                ax.annotate('*', (xp, yp), xytext=(0, 2),
                            textcoords='offset points', ha='center',
                            va='bottom', fontsize=10, color=color,
                            fontweight='bold')

    @staticmethod
    def efficiency_legend(fig, handles, brain, single_row=False):
        legend = fig.legend(handles=handles, loc='lower center',
                            bbox_to_anchor=(0.5, 0.008),
                            ncol=len(handles) if single_row else (3 if brain else min(4, len(handles))),
                            frameon=False,
                            handlelength=1.2 if single_row else 2.0,
                            handletextpad=0.4 if single_row else 0.8,
                            columnspacing=0.8 if single_row else 1.5)
        fig.canvas.draw()
        legend_top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
        fig.tight_layout(rect=[0, legend_top + 0.025, 1, 1],
                         h_pad=1.5, w_pad=1.5)

    def curves(self, ds, gain, name):
        brain, metrics, budgets, keys = self.efficiency_spec(ds, gain)
        fig, axs = plt.subplots(len(metrics)//2, 2,
                                figsize=(12.0, 6.7) if brain else (10.0, 3.6),
                                squeeze=False)
        x = np.asarray(budgets, dtype=float)
        # Increase within-budget separation without crossing neighbouring budgets.
        # All methods still correspond to the labelled tick, not the offset x.
        half_span = 0.35 * np.min(np.diff(np.log10(x)))
        offsets = np.linspace(-half_span, half_span, len(keys)) if len(keys) > 1 else [0.]
        handles = []
        for i, (ax, metric) in enumerate(zip(axs.ravel(), metrics)):
            if gain:
                ax.axhline(0, color='.45', ls='--', lw=0.8, zorder=0)
            for j, key in enumerate(keys):
                a, m = key
                label, color, marker = STYLE[key]
                xx = x * 10 ** offsets[j]
                vals, lows, highs, sig = self.efficiency_values(ds, key, metric, budgets, gain)
                dash = OBJECTIVE_LINES[m]
                face = 'white' if m == 'scratch' else color
                ax.plot(xx, vals, marker=marker, ms=5, color=color,
                        markerfacecolor=face, markeredgewidth=0.9,
                        ls=dash, lw=1.25, zorder=3)
                ax.vlines(xx, lows, highs, color=color, lw=0.9, alpha=0.65, zorder=2)
                ax.plot(xx, lows, '_', color=color, ms=4, alpha=0.65)
                ax.plot(xx, highs, '_', color=color, ms=4, alpha=0.65)
                self.significance_marks(ax, xx, highs, sig, color)
                if i == 0:
                    handles.append(Line2D([0], [0], label=label, color=color,
                                          ls=dash, marker=marker, ms=5,
                                          markerfacecolor=face, lw=1.3))
            ax.set_xscale('log')
            ax.set_xticks(x, [str(n) for n in budgets])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel('Labelled training patients' if brain else 'Labelled training cases')
            ax.set_title(f'({chr(97 + i)}) {NAMES[metric]}', loc='left', fontweight='bold')
            ax.set_ylabel(self.xlabel(metric, gain))
            ax.grid(axis='y', alpha=0.18)
            ax.margins(x=0.06, y=0.16)
        self.efficiency_legend(fig, handles, brain)
        self.save(fig, name, star_variants=True, legacy_stars=gain)

    def bars(self, ds, gain, name):
        """Add grouped bars, with the same values, CIs and star variants as curves."""
        brain, metrics, budgets, keys = self.efficiency_spec(ds, gain)
        single_row = brain and not gain and name == 'fig3_brats_absolute_bars'
        fig, axs = plt.subplots(len(metrics)//2, 2,
                                figsize=(13.6, 7.1 if single_row else 7.4) if brain else (10.5, 4.0),
                                squeeze=False)
        x = np.arange(len(budgets), dtype=float)
        slot = 0.82 / len(keys)
        handles = []
        for i, (ax, metric) in enumerate(zip(axs.ravel(), metrics)):
            ax.axhline(0, color='.45', lw=0.8, zorder=1)
            for j, key in enumerate(keys):
                a, m = key
                label, color, marker = STYLE[key]
                xx = x + (j - (len(keys) - 1)/2) * slot
                vals, lows, highs, sig = self.efficiency_values(ds, key, metric, budgets, gain)
                face = bar_facecolor(color, m)
                ax.bar(xx, vals, width=slot*0.91, facecolor=face, edgecolor=color,
                       linewidth=0.8, hatch=OBJECTIVE_HATCHES[m], zorder=2)
                # Draw exact interval endpoints, even if a percentile CI excludes its point estimate.
                ax.vlines(xx, lows, highs, color=color, lw=0.9, zorder=4)
                ax.hlines(lows, xx-slot*0.22, xx+slot*0.22, color=color, lw=0.9, zorder=4)
                ax.hlines(highs, xx-slot*0.22, xx+slot*0.22, color=color, lw=0.9, zorder=4)
                ax.plot(xx, vals, linestyle='none', marker=marker, ms=3.7,
                        color=color, markerfacecolor='white' if m == 'scratch' else color,
                        zorder=5)
                self.significance_marks(ax, xx, highs, sig, color)
                if i == 0:
                    handles.append(Patch(facecolor=face, edgecolor=color,
                                         hatch=OBJECTIVE_HATCHES[m], label=label))
            ax.set_xticks(x, [str(n) for n in budgets])
            ax.set_xlabel('Labelled training patients' if brain else 'Labelled training cases')
            ax.set_ylabel(self.xlabel(metric, gain))
            ax.set_title(f'({chr(97 + i)}) {NAMES[metric]}', loc='left', fontweight='bold')
            ax.grid(axis='y', alpha=0.18)
            ax.set_axisbelow(True)
            ax.margins(x=0.025, y=0.14)
            if not gain:
                if 'Dice' in metric:
                    lower = 0.0
                    if ds == 'CARE' and metric == 'Dice' and name == 'fig4_care_absolute_bars':
                        lower = 0.3
                        # Do not silently clip any mean or confidence interval.
                        lowest = min(
                            float(np.min(v))
                            for key in keys
                            for v in self.efficiency_values(ds, key, metric, budgets, gain)[:2]
                        )
                        if lowest < lower:
                            lower = max(0.0, np.floor(lowest * 10) / 10)
                            print(f'CARE Dice: lowering axis minimum to {lower:.1f} '
                                  f'to retain all confidence intervals (minimum {lowest:.3f}).')
                        ax.set_yticks(np.arange(lower, 1.001, 0.1))
                    ax.set_ylim(lower, max(1.0, ax.get_ylim()[1]))
                else:
                    ax.set_ylim(bottom=0)
        self.efficiency_legend(fig, handles, brain, single_row=single_row)
        self.save(fig, name, star_variants=True, legacy_stars=gain)

    def frozen(self):
        fig, axs = self.panels(METRICS, True)
        for i, (ax, metric) in enumerate(zip(axs, METRICS)):
            for j, key in enumerate(METHODS):
                a, m = key
                _, color, _ = STYLE[key]
                p = brain_path(a, m, 660)
                frozen = self.score('BraTS', frozen_path(a, m), metric)
                full = self.score('BraTS', p, metric)
                t = self.test('BraTS', metric, 'frozen_ablation', 660, path_A=p)
                ax.plot([frozen['mean'], full['mean']], [j, j], color='.7', lw=1.5, zorder=1)
                ax.plot(frozen['mean'], j, 'o', mfc='white', mec=color, ms=5, zorder=2)
                ax.plot(full['mean'], j, 'o', color=color, ms=5, zorder=3)
                if t.significant:
                    ax.annotate(
                        '*',
                        (max(full['mean'], frozen['mean']), j),
                        xytext=(5, 0),
                        textcoords='offset points',
                        va='center',
                        fontsize=12,
                        fontweight='bold'
                    )
            ax.set_yticks(
                range(len(METHODS)),
                [STYLE[k][0] for k in METHODS] if i % 2 == 0 else [''] * len(METHODS)
            )
            ax.invert_yaxis()
            ax.margins(x=0.17, y=0.13)
            ax.set_title(f'({chr(97 + i)}) {NAMES[metric]}', loc='left', fontweight='bold')
            ax.set_xlabel(self.xlabel(metric, False))
            ax.grid(axis='x', alpha=0.18)

        fig.tight_layout(w_pad=1.4, h_pad=1.8)
        self.save(fig, 'appendix_frozen_vs_finetuned', star_variants=True, legacy_stars=True)

    def appendix_contrasts(self):
        labels = [STYLE[k][0] for k in METHODS]
        self.forest(
            'gain_change',
            'appendix_gain_change_8_vs_660',
            labels,
            [{'comparison': f'{a}/{m}: gain at 8 vs 660'} for a, m in METHODS],
            budget=8,
            one_row=True
        )

        self.forest(
            'frozen_ablation',
            'appendix_finetuning_gains',
            labels,
            [{'path_A': brain_path(*k, 660)} for k in METHODS],
            one_row=True
        )

    def run(self):
        labels = [STYLE[k][0] for k in METHODS]
        self.forest(
            'matched_scratch',
            'fig2_brats_full_gains',
            labels,
            [{'path_A': brain_path(*k, 660)} for k in METHODS]
        )

        self.full_absolute()
        self.curves('BraTS', False, 'fig3_brats_absolute')
        self.curves('BraTS', True, 'fig3_brats_gains')
        self.bars('BraTS', False, 'fig3_brats_absolute_bars')
        self.bars('BraTS', True, 'fig3_brats_gains_bars')
        self.curves('CARE', False, 'fig4_care_absolute')
        self.curves('CARE', True, 'fig4_care_gains')
        self.bars('CARE', False, 'fig4_care_absolute_bars')
        self.bars('CARE', True, 'fig4_care_gains_bars')
        self.forest(
            'objective_architecture',
            'appendix_rq2_direct_contrasts',
            [
                'VoCo vs AMAES (UNet-B)',
                'VoCo vs Neuro-JEPA (ViT-Tiny)',
                'VoCo gain: ViT-Tiny vs UNet-B'
            ],
            [{'comparison': c} for c in [
                'unet_b: voco vs amaes',
                'vit_tiny: voco vs jepa',
                'VoCo gain: ViT-Tiny vs UNet-B'
            ]]
        )

        self.forest(
            'objective_architecture',
            'fig3_brats_rq2_direct_contrasts',
            [
                'VoCo vs AMAES\n(UNet-B)',
                'VoCo vs Neuro-JEPA\n(ViT-Tiny)',
                'VoCo gain:\nViT-Tiny vs UNet-B'
            ],
            [{'comparison': c} for c in [
                'unet_b: voco vs amaes',
                'vit_tiny: voco vs jepa',
                'VoCo gain: ViT-Tiny vs UNet-B'
            ]],
            one_row=True
        )
        self.frozen()
        self.appendix_contrasts()
        print('Saved figures to', self.out.resolve())


def combined_region_gains(stats, out, formats=('pdf', 'png')):
    regions = ['Macro', 'ET', 'TC', 'WT']
    fig, axs = plt.subplots(
        4, 4,
        figsize=(12, 7),
        sharex='col',
        sharey=True
    )
    labels = [STYLE[k][0] for k in METHODS]

    for r, region in enumerate(regions):
        figures = Figures(stats, out, region=region, formats=formats)

        for c, metric in enumerate(METRICS):
            ax = axs[r, c]
            ax.axvline(
                0, color='0.45', ls='--',
                lw=0.8, zorder=0
            )

            for j, key in enumerate(METHODS):
                path = brain_path(*key, 660)
                result = figures.test(
                    'BraTS',
                    metric,
                    'matched_scratch',
                    660,
                    path_A=path
                )
                color = '#0072B2' if result.mean_gain >= 0 else '#D55E00'
                ax.hlines(
                    j, result.ci_low, result.ci_high,
                    color=color, lw=1.3
                )
                ax.plot(
                    [result.ci_low, result.ci_high],
                    [j, j], '|', color=color, ms=4
                )
                ax.plot(
                    result.mean_gain, j, 'o',
                    color=color, ms=4
                )

                if result.significant:
                    ax.annotate(
                        '*', (result.ci_high, j),
                        xytext=(3, 0),
                        textcoords='offset points',
                        va='center',
                        fontsize=10,
                        fontweight='bold'
                    )

            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)
            ax.tick_params(
                axis='y',
                labelleft=(c == 0),
                labelsize=8
            )
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.grid(axis='x', alpha=0.18)
            ax.margins(x=0.15)

            if r == 0:
                ax.set_title(
                    NAMES[metric],
                    fontweight='bold'
                )

            if c == 0:
                ax.set_ylabel(
                    'Macro-average' if region == 'Macro' else region,
                    fontweight='bold',
                    fontsize=11
                )

            if r == len(regions) - 1:
                ax.set_xlabel(
                    figures.xlabel(metric, True)
                )

    fig.tight_layout(w_pad=0.8, h_pad=0.8)
    figures.save(fig, 'fig2_brats_combined_gains', star_variants=True, legacy_stars=True)



def cardiac_structure_analysis(stats, out, formats=('pdf', 'png')):
    """Optional descriptive outputs; no new tests or claims about anatomy size."""
    out = Path(out)
    scores = pd.read_csv(stats / 'model_scores.csv')
    tests = pd.read_csv(stats / 'all_tests.csv')
    records = []
    for n in sorted(HEART):
        for region in CARE_STRUCTURES:
            for metric in ('Dice', 'HD95'):
                for a, m in ALL_HEART:
                    path = heart_path(m, n)
                    r = Figures.row(scores, dataset='CARE', path=path,
                                    metric=metric, region=region)
                    record = dict(budget=n, structure=region, metric=metric,
                                  architecture=a, method=m, n=r['n'],
                                  mean=r['mean'], sd=r['sd'],
                                  ci_low=r['ci_low'], ci_high=r['ci_high'],
                                  gain=np.nan, gain_ci_low=np.nan, gain_ci_high=np.nan)
                    if m in ('amaes', 'voco'):
                        t = Figures.row(tests, dataset='CARE', path_A=path,
                                        family='matched_scratch', budget=n,
                                        metric=metric, region=region)
                        record.update(gain=t.mean_gain, gain_ci_low=t.ci_low,
                                      gain_ci_high=t.ci_high)
                    records.append(record)
    df = pd.DataFrame(records)
    df.to_csv(out / 'care_structure_summary.csv', index=False)
    # Difficulty ranking across four evaluated configurations, not independent model samples.
    difficulty = (df.groupby(['budget', 'metric', 'structure'], as_index=False)
                  .agg(mean_across_models=('mean', 'mean'),
                       min_model_mean=('mean', 'min'), max_model_mean=('mean', 'max')))
    difficulty['difficulty_rank'] = difficulty.groupby(['budget', 'metric'])['mean_across_models'].rank(
        method='min', ascending=True)
    hd = difficulty.metric == 'HD95'
    difficulty.loc[hd, 'difficulty_rank'] = difficulty.loc[hd].groupby('budget')['mean_across_models'].rank(
        method='min', ascending=False)
    difficulty.sort_values(['budget', 'metric', 'difficulty_rank']).to_csv(
        out / 'care_structure_difficulty.csv', index=False)

    # Full supervision: show absolute difficulty and architecture-matched paired differences.
    full = df[df.budget == max(HEART)]
    figures = Figures(stats, out, formats=formats)
    for gain, name in [(False, 'appendix_care_structure_full_absolute'),
                       (True, 'appendix_care_structure_full_gains')]:
        keys = [k for k in ALL_HEART if k[1] in ('amaes', 'voco')] if gain else [
            ('unet_b', 'scratch'), ('unet_b', 'amaes'),
            ('unet_b', 'voco'), ('nnunet', 'nnunet')]
        fig, axs = plt.subplots(1, 2, figsize=(9.7, 4.3), sharey=True)
        y = np.arange(len(CARE_STRUCTURES))
        offsets = np.linspace(-0.28, 0.28, len(keys))
        handles = []
        for i, (ax, metric) in enumerate(zip(axs, ['Dice', 'HD95'])):
            if gain:
                ax.axvline(0, color='.45', ls='--', lw=.8)
            for offset, key in zip(offsets, keys):
                a, m = key
                label, color, marker = STYLE[key]
                r = (full[(full.metric == metric) & (full.method == m)]
                     .set_index('structure').loc[CARE_STRUCTURES])
                v = r['gain' if gain else 'mean']
                lo = r['gain_ci_low' if gain else 'ci_low']
                hi = r['gain_ci_high' if gain else 'ci_high']
                yy = y + offset
                ax.hlines(yy, lo, hi, color=color, lw=1.2)
                ax.plot(lo, yy, '|', color=color, ms=4)
                ax.plot(hi, yy, '|', color=color, ms=4)
                ax.plot(v, yy, linestyle='none', marker=marker, color=color,
                        markerfacecolor='white' if m == 'scratch' else color, ms=5)
                if i == 0:
                    handles.append(Line2D([0], [0], linestyle='none', marker=marker,
                                          color=color, markerfacecolor='white' if m == 'scratch' else color,
                                          label=label))
            ax.set_yticks(y, CARE_STRUCTURES)
            ax.set_ylim(len(y)-.5, -.5)
            ax.set_xlabel(figures.xlabel(metric, gain))
            ax.set_title(f'({chr(97+i)}) {metric}', loc='left', fontweight='bold')
            ax.grid(axis='x', alpha=.18)
            ax.margins(x=.12)
        figures.efficiency_legend(fig, handles, False)
        figures.save(fig, name)
    print('Saved optional cardiac structure analysis to', out.resolve())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stats', type=Path, default=PROJECT_ROOT / 'artifacts' / 'significance_tests')
    p.add_argument(
        '--output',
        type=Path,
        default=PROJECT_ROOT / 'artifacts' / 'figures' / 'significance_plots'
    )
    p.add_argument(
        '--absolute-stars',
        action='store_true',
        help='Compatibility flag; both asterisk variants are now always generated'
    )
    p.add_argument('--cardiac-structures', action='store_true',
                   help='Also generate exploratory structure-specific CARE outputs')
    p.add_argument('--format', choices=('pdf', 'png', 'both'), default='both',
                   help='Figure output format (default: both PDF and PNG)')
    p.add_argument('--only-appendix-contrasts', action='store_true',
                   help='Generate only the gain-change and finetuning-gain forest plots')
    p.add_argument('--only-care-absolute-bars', action='store_true',
                   help='Generate only the cardiac CT absolute label-efficiency bar figure')
    args = p.parse_args()
    formats = ('pdf', 'png') if args.format == 'both' else (args.format,)
    if args.only_care_absolute_bars:
        figures = Figures(args.stats, args.output, args.absolute_stars, formats=formats)
        figures.bars('CARE', False, 'fig4_care_absolute_bars')
        print('Saved cardiac CT absolute bars to', figures.out.resolve())
        sys.exit(0)
    if args.only_appendix_contrasts:
        figures = Figures(args.stats, args.output, args.absolute_stars, formats=formats)
        figures.appendix_contrasts()
        print('Saved appendix contrasts to', figures.out.resolve())
        sys.exit(0)
    Figures(args.stats, args.output, args.absolute_stars, formats=formats).run()

    for region in ['WT', 'TC', 'ET']:
        figures = Figures(
            args.stats,
            args.output,
            args.absolute_stars,
            region=region,
            formats=formats
        )

        figures.full_absolute(
            f'appendix_brats_full_absolute_{region}'
        )

        figures.forest(
            'matched_scratch',
            f'appendix_brats_full_gains_{region}',
            [STYLE[k][0] for k in METHODS],
            [{'path_A': brain_path(*k, 660)} for k in METHODS]
        )

        figures.curves(
            'BraTS',
            False,
            f'appendix_brats_label_efficiency_{region}'
        )

        figures.curves(
            'BraTS',
            True,
            f'appendix_brats_label_efficiency_gains_{region}'
        )

    combined_region_gains(args.stats, args.output, formats=formats)
    if args.cardiac_structures:
        cardiac_structure_analysis(args.stats, args.output, formats=formats)