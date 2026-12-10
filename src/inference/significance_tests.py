#!/usr/bin/env python3
"""MIDL paired t-tests and patient-level bootstrap CIs. CPU only.
Install in src/inference/. Run from any working directory; paths default to the repository root.
Override with --root path/to/results or --output path/to/statistics.
Default: unadjusted p-values; optional Holm correction per budget or research question.
All unadjusted tests, CARE and secondary tests are exploratory.
--check-only validates the input files and writes the input audit CSV.
"""

import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
def ttest_1samp(*args, **kwargs):
    from scipy.stats import ttest_1samp as _ttest_1samp
    return _ttest_1samp(*args, **kwargs)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BRAIN = [8, 83, 330, 660]
HEART = [1, 6, 21, 42]
METHODS = [
    ('unet_b', 'amaes'),
    ('unet_b', 'voco'),
    ('mmunetvae', 'fomo2jomo'),
    ('vit_tiny', 'voco'),
    ('vit_tiny', 'jepa')
]
METRICS = ['Legacy_Dice', 'Legacy_HD95', 'LesionWise_Score_Dice', 'LesionWise_Score_HD95']
LABELS = {'BraTS': ['ET', 'TC', 'WT'], 'CARE': ['MYO', 'LA', 'LV', 'RA', 'RV', 'AO', 'PA']}
EXPECTED = {'BraTS': (209, 190), 'CARE': (12, 12)}


def brain_path(a, m, n):
    if m == 'scratch':
        if n == 660:
            return f'{a}/from_scratch_brats_men'
        return f'{a}/' + (
            f'scratch_label_eff_{n}patients'
            if a == 'mmunetvae'
            else f'from_scratch_brats_men_label_eff_{n}patients'
        )
    if m == 'nnunet':
        return f"nnunet/brats/brats_bestckpt_{('full' if n == 660 else n)}"
    if m == 'fomo2jomo':
        suffix = 'encoder_only_unfrozen_v1' if n == 660 else f'label_eff_v1_{n}patients'
    elif n == 660:
        suffix = 'encoder_only'
    else:
        suffix = f"encoder_only_{('unfrozen_' if m == 'amaes' else '')}label_eff_{n}patients"
    return f'{a}/{m}/{suffix}'


def heart_path(m, n):
    if m == 'scratch':
        return 'unet_b/from_scratch_care' + ('' if n == 42 else f'_label_eff_{n}cases')
    if m == 'nnunet':
        return f"nnunet/care/{('full' if n == 42 else 'n' + str(n))}_bestckpt"
    if n == 42:
        return f'unet_b/{m}/encoder_only_unfrozen_care'
    suffix = f'encoder_only_unfrozen_care_label_eff_{n}cases' if m == 'amaes' else f'voco_unetb_care_label_eff_{n}cases'
    return f'unet_b/{m}/{suffix}'


def frozen_path(a, m):
    return f'{a}/{m}/' + ('encoder_only_frozen_v1' if m == 'fomo2jomo' else 'encoder_only_frozen')


def inventory(supplementary=False):
    paths = set()
    for a, m in METHODS:
        for n in BRAIN:
            for method in (m, 'scratch', 'nnunet') if supplementary else (m, 'scratch'):
                paths.add(('BraTS', brain_path(a, method, n)))
        if supplementary:
            paths.add(('BraTS', frozen_path(a, m)))
    for n in HEART:
        for m in ('amaes', 'voco', 'scratch', 'nnunet') if supplementary else ('amaes', 'voco', 'scratch'):
            paths.add(('CARE', heart_path(m, n)))
    return sorted(paths)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return adjusted


class Analysis:

    def __init__(self, root, bootstrap, seed, supplementary=False):
        self.root = Path(root)
        self.bootstrap = bootstrap
        self.supplementary = supplementary
        self.seed = seed

        # Shared bootstrap weights preserve pairing across models and budgets.
        self.weights = {
            ds: np.random.default_rng(seed + i).multinomial(
                n, np.full(n, 1 / n), size=bootstrap
            ).astype(float) / n
            for i, (ds, (_, n)) in enumerate(EXPECTED.items())
        }
        self.data = {}
        self.case_data = {}
        self.reference = {}
        self.rows = []
        self.audit = []

    def load(self, ds, path):
        key = (ds, path)
        if key in self.data:
            return self.data[key]
        brain = ds == 'BraTS'
        label = 'Labels' if brain else 'Label'
        metrics = METRICS if brain else ['Dice', 'HD95']
        labels = LABELS[ds]
        p = self.root / path / ('brats_men_metrics.csv' if brain else 'care_metrics.csv')
        df = pd.read_csv(p, dtype={'Case': str, label: str})

        required = ['Case', label] + metrics
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f'{p}: missing columns {sorted(missing)}')
        if df[required].isna().any().any() or df.duplicated(['Case', label]).any():
            raise ValueError(f'{p}: missing values or duplicate case/label rows')
        df = df[required].copy()
        df['Case'] = df.Case.str.strip().str.replace('\\.nii(?:\\.gz)?$', '', regex=True)
        df[label] = df[label].str.strip()
        if df.duplicated(['Case', label]).any():
            raise ValueError(f'{p}: duplicate normalised IDs')
        for m in metrics:
            df[m] = pd.to_numeric(df[m], errors='raise')
        if not np.isfinite(df[metrics].to_numpy()).all():
            raise ValueError(f'{p}: nonfinite metrics')
        for m in metrics:
            if 'Dice' in m and (not df[m].between(0, 1).all()):
                raise ValueError(f'{p}: Dice outside [0,1]')
            if 'HD95' in m and (df[m] < 0).any():
                raise ValueError(f'{p}: negative HD95')

        cases = set(df.Case)
        n_cases, n_patients = EXPECTED[ds]
        if len(cases) != n_cases:
            raise ValueError(f'{p}: expected {n_cases} cases, found {len(cases)}')
        if set(df[label]) != set(labels) or not (df.groupby('Case')[label].nunique() == len(labels)).all():
            raise ValueError(f'{p}: unexpected/missing labels')
        if ds in self.reference and cases != self.reference[ds]:
            ref = self.reference[ds]
            raise ValueError(f'{p}: mismatched cases: missing={sorted(ref - cases)}, extra={sorted(cases - ref)}')
        self.reference[ds] = cases
        if brain:
            df['Patient'] = df.Case.str.extract(
                '^BraTS-MEN-(\\d+)-\\d+(?:\\.nii(?:\\.gz)?)?$',
                expand=False
            )
            if df.Patient.isna().any():
                raise ValueError(f'{p}: cannot parse patient IDs')
        else:
            df['Patient'] = df.Case
        if df.Patient.nunique() != n_patients:
            raise ValueError(f'{p}: expected {n_patients} patients, found {df.Patient.nunique()}')

        case = df.set_index(['Case', label])[metrics].unstack(label)
        patient = df.groupby(['Patient', label])[metrics].mean().unstack(label)
        for frame in (case, patient):
            for m in metrics:
                frame[m, 'Macro'] = frame[m][labels].mean(axis=1)
        self.case_data[key] = case.sort_index().sort_index(axis=1)
        self.data[key] = patient.sort_index().sort_index(axis=1)

        # Cross-check cardiac macro scores against the case summary when available.
        summary = p.parent / 'care_case_summary.csv'
        if not brain and summary.exists():
            s = pd.read_csv(summary, dtype={'Case': str}).set_index('Case').sort_index()
            if not s.index.equals(self.case_data[key].index):
                raise ValueError(f'{summary}: mismatched cases')
            for m in metrics:
                if not np.allclose(
                    s['Mean_' + m],
                    self.case_data[key][m, 'Macro'],
                    rtol=1e-08,
                    atol=1e-09
                ):
                    raise ValueError(f'{summary}: macro {m} differs from structure CSV')

        self.audit.append(dict(
            dataset=ds,
            path=str(p),
            cases=n_cases,
            patients=n_patients,
            rows=len(df),
            repeated_patients=int((df[['Patient', 'Case']].drop_duplicates().groupby('Patient').size() > 1).sum())
        ))
        return self.data[key]

    def validate(self):
        errors = []
        for ds, path in inventory(self.supplementary):
            try:
                self.load(ds, path)
            except (OSError, ValueError, KeyError) as e:
                errors.append(str(e))
        if errors:
            raise SystemExit('Input validation failed; no tests run:\n' + '\n'.join(errors))
        print(f'Validated {len(self.data)} evaluation files: BraTS 209 scans / 190 patients; CARE 12 cases.')

    @staticmethod
    def gain(a, b):
        if not a.index.equals(b.index) or not a.columns.equals(b.columns):
            raise ValueError('Unmatched patient/metric indices')
        d = a - b
        for col in d.columns:
            if 'HD95' in col[0]:
                d[col] = -d[col]
        return d

    def ci(self, ds, v):
        return np.quantile(self.weights[ds] @ np.asarray(v), [0.025, 0.975])

    def test(self, ds, family, comparison, budget, d, pa='', pb='', regions=False):
        for metric, region in d.columns:
            if region != 'Macro' and (not regions):
                continue
            v = d[metric, region].to_numpy()
            n = len(v)
            mean = v.mean()
            sd = v.std(ddof=1)

            # A constant nonzero difference has no defined t statistic.
            if np.ptp(v) <= 1e-12:
                t, p = (0.0, 1.0) if abs(mean) <= 1e-12 else (np.nan, np.nan)
                status = 'all_zero' if abs(mean) <= 1e-12 else 'constant_nonzero_undefined'
            else:
                t, p = ttest_1samp(v, 0.0)
                status = 'ok'
            lo, hi = self.ci(ds, v)
            self.rows.append(dict(
                dataset=ds,
                family=family,
                comparison=comparison,
                budget=budget,
                metric=metric,
                region=region,
                path_A=pa,
                path_B=pb,
                n=n,
                mean_gain=mean,
                sd_gain=sd,
                median_gain=np.median(v),
                ci_low=lo,
                ci_high=hi,
                t_stat=t,
                df=n - 1,
                p_raw=p,
                status=status,
                n_better=int((v > 1e-12).sum()),
                n_worse=int((v < -1e-12).sum()),
                n_tied=int((abs(v) <= 1e-12).sum())
            ))

    def compare(self, ds, family, name, n, pa, pb, regions=False):
        d = self.gain(self.data[ds, pa], self.data[ds, pb])
        self.test(ds, family, name, n, d, pa, pb, regions)
        return d

    def run(self, correction):
        for a, m in METHODS:
            gains = {}
            for n in BRAIN:
                gains[n] = self.compare(
                    'BraTS',
                    'matched_scratch',
                    f'{a}/{m} vs scratch',
                    n,
                    brain_path(a, m, n),
                    brain_path(a, 'scratch', n),
                    True
                )
            self.test(
                'BraTS',
                'gain_change',
                f'{a}/{m}: gain at 8 vs 660',
                8,
                gains[8] - gains[660]
            )
            self.compare(
                'BraTS',
                'frozen_ablation',
                f'{a}/{m}: full vs frozen',
                660,
                brain_path(a, m, 660),
                frozen_path(a, m),
                True
            )
        for a, m1, m2 in [('unet_b', 'voco', 'amaes'), ('vit_tiny', 'voco', 'jepa')]:
            self.compare(
                'BraTS',
                'objective_architecture',
                f'{a}: {m1} vs {m2}',
                660,
                brain_path(a, m1, 660),
                brain_path(a, m2, 660)
            )
        d1 = self.gain(
            self.data['BraTS', brain_path('vit_tiny', 'voco', 660)],
            self.data['BraTS', brain_path('vit_tiny', 'scratch', 660)]
        )
        d2 = self.gain(
            self.data['BraTS', brain_path('unet_b', 'voco', 660)],
            self.data['BraTS', brain_path('unet_b', 'scratch', 660)]
        )
        self.test('BraTS', 'objective_architecture', 'VoCo gain: ViT-Tiny vs UNet-B', 660, d1 - d2)
        for m in ('amaes', 'voco'):
            for n in HEART:
                self.compare(
                    'CARE',
                    'matched_scratch',
                    f'{m} vs scratch',
                    n,
                    heart_path(m, n),
                    heart_path('scratch', n),
                    True
                )

        df = pd.DataFrame(self.rows)
        df['scope'] = np.where(df.region == 'Macro', 'macro', 'structure')
        df['tier'] = np.where(
            (df.scope == 'macro') & (df.family != 'frozen_ablation'),
            'core',
            'secondary'
        )
        df['correction_family'] = df.dataset + '|' + df.family + '|' + df.scope

        matched = df.family == 'matched_scratch'
        if correction == 'budget':
            df.loc[matched, 'correction_family'] += '|' + df.loc[matched, 'budget'].astype(str)
        elif correction == 'rq':
            brain = matched & (df.dataset == 'BraTS')
            df.loc[brain, 'correction_family'] += np.where(
                df.loc[brain, 'budget'] == 660,
                '|full',
                '|reduced'
            )

        # Undefined tests still count towards the planned correction family.
        df['family_size'] = df.groupby('correction_family').p_raw.transform('size')
        if correction == 'none':
            df['p_holm'] = np.nan
            df['p_used'] = df.p_raw
        else:
            df['p_holm'] = df.groupby('correction_family').p_raw.transform(lambda p: holm(p.fillna(1)))
            df.loc[df.p_raw.isna(), 'p_holm'] = np.nan
            df['p_used'] = df.p_holm
        df['correction'] = correction
        df['significant'] = df.p_used < 0.05
        df['marker'] = np.where(df.significant, '*', '')
        assert len(df) == 560 and (df.tier == 'core').sum() == 128
        return df

    def scores(self):
        rows = []
        info = {}
        for n in BRAIN:
            for a, m in METHODS + [(a, 'scratch') for a in ['unet_b', 'mmunetvae', 'vit_tiny']] + [('nnunet', 'nnunet')]:
                info['BraTS', brain_path(a, m, n)] = (
                    a,
                    m,
                    n,
                    'finetuned' if m not in ('nnunet', 'scratch') else 'supervised'
                )
        for a, m in METHODS:
            info['BraTS', frozen_path(a, m)] = (a, m, 660, 'frozen')
        for n in HEART:
            for m in ['scratch', 'amaes', 'voco', 'nnunet']:
                info['CARE', heart_path(m, n)] = (
                    'nnunet' if m == 'nnunet' else 'unet_b',
                    m,
                    n,
                    'finetuned' if m in ('amaes', 'voco') else 'supervised'
                )

        for (ds, path), frame in self.data.items():
            architecture, method, budget, adaptation = info[ds, path]
            for metric, region in frame.columns:
                v = frame[metric, region]
                c = self.case_data[ds, path][metric, region]
                lo, hi = self.ci(ds, v)
                rows.append(dict(
                    dataset=ds,
                    path=path,
                    architecture=architecture,
                    method=method,
                    budget=budget,
                    adaptation=adaptation,
                    metric=metric,
                    region=region,
                    n=len(v),
                    mean=v.mean(),
                    sd=v.std(ddof=1),
                    ci_low=lo,
                    ci_high=hi,
                    case_mean=c.mean(),
                    case_sd=c.std(ddof=1)
                ))
        return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--root',
        type=Path,
        default=PROJECT_ROOT / 'artifacts' / 'results',
        help='Raw evaluation CSV directory (default: repository/artifacts/results)'
    )
    ap.add_argument(
        '--output',
        type=Path,
        default=PROJECT_ROOT / 'artifacts' / 'significance_tests',
        help='Output directory (default: repository/artifacts/significance_tests)'
    )
    ap.add_argument('--bootstrap', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument(
        '--correction',
        choices=['budget', 'rq', 'none'],
        default='none',
        help='none (default): exploratory unadjusted p-values; budget: Holm per dataset/budget; rq: Holm by research question'
    )
    ap.add_argument('--check-only', action='store_true')

    args = ap.parse_args()
    if args.bootstrap < 1000:
        ap.error('at least 1000 bootstrap resamples required')
    a = Analysis(args.root, args.bootstrap, args.seed, True)
    a.validate()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(a.audit).to_csv(out / 'input_audit.csv', index=False)
    if args.check_only:
        return

    df = a.run(args.correction)
    scores = a.scores()
    df.to_csv(out / 'all_tests.csv', index=False)
    df[df.tier == 'core'].to_csv(out / 'core_tests.csv', index=False)
    df[df.significant].to_csv(out / 'significant_tests.csv', index=False)
    scores.to_csv(out / 'model_scores.csv', index=False)
    for family, name in [
        ('matched_scratch', 'appendix_scores'),
        ('frozen_ablation', 'ablation_scores')
    ]:
        markers = df[df.family == family][[
            'dataset',
            'path_A',
            'metric',
            'region',
            'path_B',
            'mean_gain',
            'ci_low',
            'ci_high',
            'p_raw',
            'p_holm',
            'p_used',
            'marker'
        ]].rename(columns={'path_A': 'path', 'ci_low': 'gain_ci_low', 'ci_high': 'gain_ci_high'})
        tab = scores.merge(
            markers,
            on=['dataset', 'path', 'metric', 'region'],
            how='left',
            validate='one_to_one'
        )
        tab['marker'] = tab.marker.fillna('')
        if family == 'matched_scratch':
            tab = tab[tab.adaptation != 'frozen'].copy()
        else:
            tab = tab[(tab.dataset == 'BraTS') & (tab.budget == 660) & tab.adaptation.isin(['finetuned', 'frozen'])].copy()
        tab['mean_sd_with_marker'] = tab.apply(
            lambda r: f"{r['mean']:.3f} ± {r.sd:.3f}{r.marker}",
            axis=1
        )
        tab.to_csv(out / (name + '.csv'), index=False)
    df.groupby('correction_family').agg(
        tests=('p_raw', 'size'),
        significant=('significant', 'sum')
    ).reset_index().to_csv(out / 'family_summary.csv', index=False)

    meta = dict(
        test='Two-sided paired t-test (one-sample t-test of oriented differences)',
        correction=args.correction,
        alpha=0.05,
        bootstrap=args.bootstrap,
        seed=args.seed,
        ci='Pointwise percentile patient bootstrap, not multiplicity adjusted',
        unit='Patient; repeated BraTS scans averaged within patient, then equal-weight region macro',
        gain='Dice A-B; HD95 B-A; positive is favourable',
        limitations='Conditional on fixed trained models and training subsets; CARE n=12 and skewed differences make inference exploratory; region and ablation tests secondary; unadjusted tests are exploratory; no study-wide FWER control across separate families.',
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__
    )
    (out / 'analysis_settings.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'Saved {len(df)} tests, including 128 core comparisons, and {len(scores)} descriptive rows to {out.resolve()}')
if __name__ == '__main__':
    main()
