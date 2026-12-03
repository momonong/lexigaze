"""Verify held-out membership, estimates, bootstrap intervals and output hashes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir', type=Path, required=True)
parser.add_argument('--prepared-dir', type=Path)
args = parser.parse_args()
root = args.run_dir
prepared_dir = args.prepared_dir or root
summary = json.loads((root / 'text_ablation_summary.json').read_text(encoding='utf-8'))
folds = pd.read_csv(root / 'text_ablation_folds.csv')
metrics = pd.read_csv(root / 'text_ablation_metrics.csv')
assert len(metrics) == 56 and len(folds) == 50
assert (metrics.ci_low <= metrics.estimate).all() and (metrics.ci_high >= metrics.estimate).all()
assert np.all(np.isfinite(metrics[['estimate','ci_low','ci_high']]))
for key, filename in [('metrics', 'text_ablation_metrics.csv'), ('fold_metrics','text_ablation_folds.csv')]:
    with (root / filename).open('rb') as handle:
        assert hashlib.file_digest(handle,'sha256').hexdigest() == summary[f'{key}_sha256']
for corpus_index, (slug, details) in enumerate(summary['corpora'].items()):
    with (root / details['oof_file']).open('rb') as handle:
        assert hashlib.file_digest(handle,'sha256').hexdigest() == details['oof_sha256']
    ids = ['reader','text','document','item']
    rows = pd.read_csv(prepared_dir / f'{slug}_rows.csv.gz', dtype={'reader':str,'text':str,'document':str})
    oof = pd.read_csv(root / details['oof_file'], dtype={'reader':str,'text':str,'document':str})
    assert not rows.duplicated(ids).any() and not oof.duplicated(ids).any()
    assert (rows[ids] == oof[ids]).all().all()
    np.testing.assert_allclose(np.log1p(rows.trt_ms), oof.log_trt, rtol=1e-12)
    assert oof.groupby('reader').reader_fold.nunique().max() == 1
    assert oof.groupby('text').text_fold.nunique().max() == 1
    assert oof.groupby('document').text_fold.nunique().max() == 1
    cell = folds[folds.corpus.eq(details['corpus'])]
    assert cell.test_rows.sum() == len(rows) == details['counts']['rows']
    assert (cell.scorable_test_reader_clusters == cell.test_readers).all()
    assert (cell.scorable_test_text_clusters == cell.test_texts).all()
    for rec in cell.itertuples():
        train = oof[oof.reader_fold.ne(rec.reader_fold) & oof.text_fold.ne(rec.text_fold)]
        test = oof[oof.reader_fold.eq(rec.reader_fold) & oof.text_fold.eq(rec.text_fold)]
        assert len(train) == rec.train_rows and len(test) == rec.test_rows
        assert len(train) + len(test) + rec.excluded_one_axis_rows == len(oof)
        for group in ['reader','text','document']:
            assert set(train[group]).isdisjoint(test[group])
    axes = [('reader', oof), ('text', oof.groupby(['text', 'document', 'item'], as_index=False)[
        ['log_trt', 'prediction_A', 'prediction_B', 'prediction_C', 'prediction_D']].mean())]
    for axis_index, (axis, frame) in enumerate(axes):
        # Independent SciPy calculation of every macro and every adjacent change.
        selected = metrics[metrics.corpus.eq(details['corpus']) & metrics.weighting.eq(axis)]
        groups = list(frame.groupby(axis, sort=True))
        for metric_index, (metric, function) in enumerate([('spearman', stats.spearmanr), ('pearson', stats.pearsonr)]):
            comp = selected[selected.metric.eq(metric)].set_index('contrast')
            scores = {variant: np.array([function(group.log_trt, group[f'prediction_{variant}']).statistic
                                         for _, group in groups]) for variant in 'ABCD'}
            for first, second in [('B','A'),('C','B'),('D','C')]:
                scores[f'{first}-{second}'] = scores[first] - scores[second]
            seed = summary['seed'] + 1_000 * corpus_index + 100 * axis_index + metric_index
            size = len(groups)
            draws = np.random.default_rng(seed).multinomial(size, [1 / size] * size, size=summary['bootstrap_samples'])
            for contrast, per_cluster in scores.items():
                assert math.isclose(comp.loc[contrast, 'estimate'], per_cluster.mean(), abs_tol=1e-12)
                bounds = np.quantile(draws @ per_cluster / size, [0.025, 0.975])
                np.testing.assert_allclose(bounds, comp.loc[contrast, ['ci_low', 'ci_high']].astype(float), atol=1e-12)
    print(details['corpus'], 'exact OOF coverage:',len(oof), 'fold min-max',
          {col: (int(cell[col].min()),int(cell[col].max())) for col in ['train_rows','test_rows','test_readers','test_texts', 'test_word_positions']})
print('PASS 50 disjoint cells, exact original OOF row coverage, 56 independently recalculated estimates and paired intervals, output SHA-256')
