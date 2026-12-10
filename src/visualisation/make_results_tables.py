#!/usr/bin/env python3
"""Generate standalone LaTeX appendix tables from significance_tests.py outputs."""

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BRAIN_BUDGETS = (660, 330, 83, 8)
CARDIAC_BUDGETS = (42, 21, 6, 1)
BRAIN_REGIONS = ('ET', 'TC', 'WT', 'Macro')
CARDIAC_REGIONS = ('MYO', 'LA', 'LV', 'RA', 'RV', 'AO', 'PA', 'Macro')

GROUPS = {
    'nnunet': ('Supervised Reference', (('nnunet', 'nnU-Net'),)),
    'unet_b': ('UNet-B', (('scratch', 'From scratch'), ('amaes', 'AMAES'), ('voco', 'VoCo'))),
    'mmunetvae': ('MultiModalUNetVAE', (('scratch', 'From scratch'), ('fomo2jomo', 'FOMO2JOMO'))),
    'vit_tiny': ('ViT-Tiny', (('scratch', 'From scratch'), ('voco', 'VoCo'), ('jepa', 'Neuro-JEPA'))),
}

KEY = ['dataset', 'architecture', 'method', 'budget', 'adaptation', 'metric', 'region']


def load_scores(path, settings):
    scores = pd.read_csv(path, keep_default_na=True)
    required = set(KEY + ['mean', 'sd', 'n', 'p_used', 'marker'])
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    if scores.duplicated(KEY).any():
        raise ValueError(f'{path.name}: duplicate score keys')
    expected_n = scores.dataset.map({'BraTS': 190, 'CARE': 12})
    if not scores.n.eq(expected_n).all():
        raise ValueError(f'{path.name}: unexpected evaluation sample size')
    for col in ('mean', 'sd', 'p_used'):
        scores[col] = pd.to_numeric(scores[col], errors='raise')
    if not ((scores['mean'].abs() < float('inf')) & (scores.sd >= 0) & (scores.sd < float('inf'))).all():
        raise ValueError(f'{path.name}: missing or invalid descriptive values')
    scores['marker'] = scores.marker.fillna('')
    if not scores.marker.isin(['', '*']).all():
        raise ValueError(f'{path.name}: unexpected marker')
    if not scores.marker.eq(scores.p_used.lt(settings['alpha']).map({True: '*', False: ''})).all():
        raise ValueError(f'{path.name}: markers disagree with p_used and alpha')
    return scores.set_index(KEY, verify_integrity=True)


def cell(scores, key, macro_only):
    try:
        row = scores.loc[key]
    except KeyError as exc:
        raise ValueError(f'Missing score: {key}') from exc
    mark = r'\,^{*}' if row.marker == '*' and (not macro_only or key[-1] == 'Macro') else ''
    return rf'${row["mean"]:.3f} \pm {row.sd:.3f}{mark}$'


def latex_table(caption, label, column_spec, headers, body):
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        rf'\caption{{{caption}}}',
        rf'\label{{{label}}}',
        r'\small',
        r'\setlength{\tabcolsep}{2.5pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        rf'\begin{{tabular}}{{{column_spec}}}',
        r'\toprule',
        *headers,
        r'\midrule',
        *body,
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{adjustbox}',
        r'\end{table}',
    ]
    return '\n'.join(lines) + '\n'


def group_heading(name, ncols):
    return [r'\specialrule{1pt}{2pt}{2pt}', rf'\multicolumn{{{ncols}}}{{l}}{{\textbf{{{name}}}}} \\', r'\addlinespace[1pt]']


def marker_note(settings, ablation, macro_only):
    alpha = f'{settings["alpha"]:g}'
    correction = settings['correction']
    if correction == 'none':
        p_text = rf'unadjusted $p<{alpha}$'
    elif correction in ('budget', 'rq'):
        p_text = rf'Holm-adjusted $p<{alpha}$'
    else:
        raise ValueError(f'Unknown correction: {correction}')
    comparison = ('the corresponding frozen encoder' if ablation else 'the architecture-matched model trained from scratch')
    scope = 'Macro-average asterisks' if macro_only else 'Asterisks'
    note = f'{scope} indicate differences relative to {comparison} (two-sided paired $t$-test, {p_text}).'
    if macro_only:
        note += ' Region-level significance markers are omitted.'
    if correction == 'none':
        note += ' Significance results are exploratory.'
    return note


def brain_table(scores, settings, lesion, ablation, macro_only):
    metrics = ('LesionWise_Score_Dice', 'LesionWise_Score_HD95') if lesion else ('Legacy_Dice', 'Legacy_HD95')
    kind = 'Lesion-wise' if lesion else 'Voxel-wise'
    kind_slug = 'lesionwise' if lesion else 'voxelwise'
    second_col = 'Encoder' if ablation else 'Training patients'
    headers = [
        r' & & \multicolumn{2}{c}{\textbf{ET}} & \multicolumn{2}{c}{\textbf{TC}} & \multicolumn{2}{c}{\textbf{WT}} & \multicolumn{2}{c}{\textbf{Mean}} \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}',
        rf'\textbf{{Model}} & \textbf{{{second_col}}} & Dice & HD95 & Dice & HD95 & Dice & HD95 & Dice & HD95 \\',
    ]
    body = []
    for architecture, (group, methods) in GROUPS.items():
        if ablation and architecture == 'nnunet':
            continue
        body.extend(group_heading(group, 10))
        first = True
        for method, name in methods:
            if ablation and method == 'scratch':
                continue
            if not first:
                body.append(r'\cmidrule(lr){1-10}')
            first = False
            if ablation:
                rows = [(660, 'frozen', 'Frozen'), (660, 'finetuned', 'Finetuned')]
            else:
                adaptation = 'supervised' if method in ('scratch', 'nnunet') else 'finetuned'
                rows = [(n, adaptation, str(n)) for n in BRAIN_BUDGETS]
            for budget, adaptation, second in rows:
                values = [cell(scores, ('BraTS', architecture, method, budget, adaptation, metric, region), macro_only)
                          for region in BRAIN_REGIONS for metric in metrics]
                body.append(' & '.join([r'\quad ' + name, second, *values]) + r' \\')
    caption = (
        f'{kind} brain MRI segmentation results on BraTS2023-MEN, reported as mean $\\pm$ standard deviation '
        'across 190 held-out patients (209 imaging sessions, averaged within patient). '
    )
    if ablation:
        caption += 'Frozen encoders and full finetuning are compared using 660 labelled training patients. '
        label = f'tab:{kind_slug}_frozen_metrics'
        filename = f'brats_{kind_slug}_ablation.tex'
    else:
        caption += 'Models use 660, 330, 83 or 8 labelled training patients. Pretrained models are fully finetuned. '
        label = f'tab:{kind_slug}_label_efficiency'
        filename = f'brats_{kind_slug}_results.tex'
    caption += 'HD95 is in mm. The final two columns report the unweighted macro-average Dice and HD95 (with SD computed across patient-level macro scores). '
    caption += marker_note(settings, ablation, macro_only)
    return filename, latex_table(caption, label, 'llcccccccc', headers, body)


def cardiac_table(scores, settings, metric, macro_only):
    headers = [' & '.join([r'\textbf{Model}', r'\textbf{Training cases}'] +
                          [rf'\textbf{{{r if r != "Macro" else "Mean"}}}' for r in CARDIAC_REGIONS]) + r' \\']
    body = []
    for architecture in ('nnunet', 'unet_b'):
        group, methods = GROUPS[architecture]
        body.extend(group_heading(group, 10))
        for i, (method, name) in enumerate(methods):
            if i:
                body.append(r'\cmidrule(lr){1-10}')
            adaptation = 'supervised' if method in ('scratch', 'nnunet') else 'finetuned'
            for budget in CARDIAC_BUDGETS:
                values = [cell(scores, ('CARE', architecture, method, budget, adaptation, metric, region), macro_only)
                          for region in CARDIAC_REGIONS]
                body.append(' & '.join([r'\quad ' + name, str(budget), *values]) + r' \\')
    unit = ' (mm)' if metric == 'HD95' else ''
    caption = (
        f'Cardiac CT {metric}{unit} for each of the seven CARE-Whole Heart structures, reported as mean $\\pm$ '
        'standard deviation across 12 held-out test cases. Models use 42, 21, 6 or 1 labelled training cases. '
        'The final column reports the unweighted macro-average, with SD computed across case-level macro scores. '
        + marker_note(settings, False, macro_only)
    )
    return f'care_{metric.lower()}.tex', latex_table(caption, f'tab:care_{metric.lower()}', 'llcccccccc', headers, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statistics', type=Path, default=PROJECT_ROOT / 'artifacts' / 'significance_tests')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'artifacts' / 'tables' / 'significance_tables')
    parser.add_argument('--macro-only-stars', action='store_true', help='Show significance markers only on macro-average cells')
    args = parser.parse_args()

    settings = json.loads((args.statistics / 'analysis_settings.json').read_text())
    scores = load_scores(args.statistics / 'appendix_scores.csv', settings)
    ablations = load_scores(args.statistics / 'ablation_scores.csv', settings)

    tables = [brain_table(scores, settings, lesion, False, args.macro_only_stars) for lesion in (False, True)]
    tables += [brain_table(ablations, settings, lesion, True, args.macro_only_stars) for lesion in (False, True)]
    tables += [cardiac_table(scores, settings, metric, args.macro_only_stars) for metric in ('Dice', 'HD95')]

    args.output.mkdir(parents=True, exist_ok=True)
    for filename, content in tables:
        (args.output / filename).write_text(content, encoding='utf-8')
        marker_count = content.count("^{*}")
        print(f'{filename}: {marker_count} significance markers')
    print(f'Saved {len(tables)} tables to {args.output.resolve()}')


if __name__ == '__main__':
    main()
