#!/usr/bin/env python3
"""Generate CARE site-stratified LaTeX tables from case-level scores.

Default: one compact macro table and six per-site structure tables. --case-scores reads previously 
generated macro scores and produces only the compact table.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUDGETS = (42, 21, 6, 1)
SITES = ('A', 'B', 'G')
REGIONS = ('MYO', 'LA', 'LV', 'RA', 'RV', 'AO', 'PA')
METRICS = ('Dice', 'HD95')
GROUPS = (
    ('Supervised Reference', (('nnunet', 'nnU-Net'),)),
    ('UNet-B', (('scratch', 'From scratch'), ('amaes', 'AMAES'), ('voco', 'VoCo'))),
)
METHODS = tuple(m for _, methods in GROUPS for m, _ in methods)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalise(ids):
    return ids.astype('string').str.strip().str.replace(r'\.nii(?:\.gz)?$', '', regex=True)


def heart_path(m, n):
    # Same experiment paths as significance_tests.py.
    if m == 'scratch':
        return 'unet_b/from_scratch_care' + ('' if n == 42 else f'_label_eff_{n}cases')
    if m == 'nnunet':
        return f"nnunet/care/{'full' if n == 42 else 'n' + str(n)}_bestckpt"
    if n == 42:
        return f'unet_b/{m}/encoder_only_unfrozen_care'
    suffix = f'encoder_only_unfrozen_care_label_eff_{n}cases' if m == 'amaes' else f'voco_unetb_care_label_eff_{n}cases'
    return f'unet_b/{m}/{suffix}'


def load_map(path):
    d = pd.read_csv(path, dtype=str)[['Case', 'Site']].copy()
    d['Case'] = normalise(d.Case)
    d['Site'] = d.Site.str.strip().str.upper()
    require(not d.isna().any().any() and not d.Case.eq('').any(), f'{path}: blank site/case')
    require(len(d) == 12 and d.Case.is_unique, f'{path}: expected 12 unique cases')
    require(d.Site.value_counts().to_dict() == dict.fromkeys(SITES, 4),
            f'{path}: expected four verified cases per site A, B, G')
    return d


def validate_metrics(d, label):
    for m in METRICS:
        d[m] = pd.to_numeric(d[m], errors='raise')
    require(np.isfinite(d[list(METRICS)].to_numpy()).all(), f'{label}: invalid or missing metrics')
    require(d.Dice.between(0, 1).all() and d.HD95.ge(0).all(), f'{label}: invalid metric range')


def load_raw(root, mapping):
    frames = []
    expected = set(mapping.Case)
    for budget in BUDGETS:
        for method in METHODS:
            path = root / heart_path(method, budget) / 'care_metrics.csv'
            d = pd.read_csv(path, dtype={'Case': str, 'Label': str})[['Case', 'Label', *METRICS]].copy()
            d['Case'] = normalise(d.Case)
            d['Label'] = d.Label.str.strip()
            require(not d[['Case', 'Label']].isna().any().any(), f'{path}: missing IDs')
            require(len(d) == 84 and not d.duplicated(['Case', 'Label']).any(), f'{path}: expected 84 unique case/label pairs')
            require(set(d.Case) == expected and set(d.Label) == set(REGIONS), f'{path}: unexpected cases or labels')
            require(d.groupby('Case').Label.nunique().eq(7).all(), f'{path}: incomplete structures')
            validate_metrics(d, path)
            d = d.merge(mapping, on='Case', validate='many_to_one').rename(columns={'Label': 'region'})
            frames.append(d.assign(budget=budget, method=method))
    structures = pd.concat(frames, ignore_index=True)
    # Macro means computed per case BEFORE site-level mean and sample SD.
    macro = structures.groupby(['Case', 'Site', 'budget', 'method'], as_index=False)[list(METRICS)].mean()
    return pd.concat([structures, macro.assign(region='Macro')], ignore_index=True)


def load_macro(path, mapping):
    d = pd.read_csv(path, dtype={'Case': str, 'Site': str})[['Case', 'Site', 'budget', 'method', *METRICS]].copy()
    d['Case'] = normalise(d.Case)
    d['Site'] = d.Site.str.strip().str.upper()
    d['method'] = d.method.str.strip()
    d['budget'] = pd.to_numeric(d.budget, errors='raise')
    require(not d[['Case', 'Site', 'budget', 'method']].isna().any().any(), f'{path}: missing identifiers')
    require(not d.duplicated(['Case', 'budget', 'method']).any(), f'{path}: duplicate case/configuration')
    expected = {(c, b, m) for c in mapping.Case for b in BUDGETS for m in METHODS}
    require(set(d[['Case', 'budget', 'method']].itertuples(index=False, name=None)) == expected,
            f'{path}: expected all 12 cases across 16 configurations')
    check = d.merge(mapping, on='Case', suffixes=('', '_verified'), validate='many_to_one')
    require(check.Site.eq(check.Site_verified).all(), f'{path}: site assignments disagree with site map')
    validate_metrics(d, path)
    return d.assign(region='Macro')


def summarize(d):
    s = d.melt(id_vars=['Case', 'Site', 'budget', 'method', 'region'], value_vars=list(METRICS),
               var_name='metric', value_name='value')
    s = s.groupby(['Site', 'budget', 'method', 'region', 'metric']).value.agg(n='count', mean='mean', sd='std').reset_index()
    require(s.n.eq(4).all() and np.isfinite(s[['mean', 'sd']].to_numpy()).all(), 'Each cell must have four cases and finite mean/SD')
    return s


def cell(scores, site, budget, method, region, metric):
    row = scores.loc[(site, budget, method, region, metric)]
    return rf'${row["mean"]:.3f} \pm {row.sd:.3f}$'


def latex_table(caption, label, spec, headers, body):
    return '\n'.join([
        r'\begin{table}[htbp]', r'\centering', rf'\caption{{{caption}}}', rf'\label{{{label}}}',
        r'\small', r'\setlength{\tabcolsep}{2.5pt}', r'\begin{adjustbox}{max width=\linewidth}',
        rf'\begin{{tabular}}{{{spec}}}', r'\toprule', *headers, r'\midrule', *body,
        r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}', ''
    ])


def grouped_rows(ncols, values):
    rows = []
    for group, methods in GROUPS:
        rows.extend([r'\specialrule{1pt}{2pt}{2pt}',
                     rf'\multicolumn{{{ncols}}}{{l}}{{\textbf{{{group}}}}} \\', r'\addlinespace[1pt]'])
        for i, (method, name) in enumerate(methods):
            if i:
                rows.append(rf'\cmidrule(lr){{1-{ncols}}}')
            for budget in BUDGETS:
                rows.append(' & '.join([r'\quad ' + name, str(budget), *values(method, budget)]) + r' \\')
    return rows


def macro_table(scores):
    headers = [r' & & \multicolumn{2}{c}{\textbf{Site A}} & \multicolumn{2}{c}{\textbf{Site B}} & \multicolumn{2}{c}{\textbf{Site G}} \\',
               r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
               r'\textbf{Model} & \textbf{Training cases} & Dice & HD95 & Dice & HD95 & Dice & HD95 \\']
    body = grouped_rows(8, lambda m, b: [cell(scores, s, b, m, 'Macro', metric) for s in SITES for metric in METRICS])
    caption = (r'Site-stratified cardiac CT segmentation results across all labelled training-data budgets, reported as mean $\pm$ standard deviation across four held-out cases per acquisition site. '
               r'Dice and HD95 (mm) are first macro-averaged over the seven cardiac structures within each case. All three sites are represented in the full training partition. Results are descriptive; no site-level significance tests are performed.')
    return 'care_site_all_budgets.tex', latex_table(caption, 'tab:care_site_all_budgets', 'llcccccc', headers, body)


def structure_table(scores, site, metric):
    headers = [' & '.join([r'\textbf{Model}', r'\textbf{Training cases}', *[rf'\textbf{{{r}}}' for r in REGIONS], r'\textbf{Mean}']) + r' \\']
    body = grouped_rows(10, lambda m, b: [cell(scores, site, b, m, r, metric) for r in (*REGIONS, 'Macro')])
    caption = (f'Cardiac CT {metric}' + (' (mm)' if metric == 'HD95' else '') +
               rf' at acquisition Site {site}, reported as mean $\pm$ standard deviation across four held-out cases per cardiac structure and training-data budget. '
               r'The final column reports the unweighted macro-average, with SD computed across case-level macro scores. Results are descriptive; no site-level significance tests are performed.')
    slug = f'care_site_{site.lower()}_{metric.lower()}'
    return slug + '.tex', latex_table(caption, 'tab:' + slug, 'llcccccccc', headers, body)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=PROJECT_ROOT / 'artifacts' / 'results')
    p.add_argument('--site-map', type=Path, default=PROJECT_ROOT / 'artifacts' / 'figures' / 'plots' / 'care_site_map_template.csv')
    p.add_argument('--output', type=Path, default=PROJECT_ROOT / 'artifacts' / 'tables' / 'significance_tables')
    p.add_argument('--case-scores', type=Path, help='Existing care_stratified_site_case_scores.csv; macro table only')
    p.add_argument('--macro-only', action='store_true', help='Skip the six per-site structure tables')
    args = p.parse_args()
    mapping = load_map(args.site_map)
    d = load_macro(args.case_scores, mapping) if args.case_scores else load_raw(args.root, mapping)
    summary = summarize(d)
    scores = summary.set_index(['Site', 'budget', 'method', 'region', 'metric'], verify_integrity=True)
    tables = [macro_table(scores)]
    if not (args.case_scores or args.macro_only):
        tables += [structure_table(scores, s, m) for s in SITES for m in METRICS]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in tables:
        (args.output / name).write_text(content, encoding='utf-8')
        print(f'Saved {name}')
    csv_name = 'care_site_table_macro_scores.csv' if args.case_scores else 'care_site_table_scores.csv'
    summary.to_csv(args.output / csv_name, index=False)
    print(f'Saved {len(tables)} tables to {args.output.resolve()}')
    print('Existing non-site tables untouched. No site-level significance tests performed.')


if __name__ == '__main__':
    main()
