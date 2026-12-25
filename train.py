"""Train from Kaggle v4, compare on validation, evaluate once on grouped holdout."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score
from catboost import CatBoostRegressor, Pool
from xgboost import XGBRegressor

HASH = '0235a619590a51ee3b82fd6ea0a9b56c1b707c365003b52711a48a4fdd13f445'
BASE = ['square','rooms','level','levels','new_building','has_repair','has_bill_of_sale','has_mortgage']


def load(path):
    with ZipFile(path) as z:
        raw = z.read('BakuApartmentData.csv')
    if sha256(raw).hexdigest() != HASH:
        raise ValueError('Expected the v4 BakuApartmentData.csv file')
    d = pd.read_csv(path).drop(columns='Unnamed: 0')
    d[['level','levels']] = d.pop('floor').str.extract(r'^(\d+)/(\d+)$').astype(float)
    d = d.dropna().drop_duplicates()
    d = d.query('35 <= square <= 200 and 1 <= rooms <= 5 and 1 <= level <= levels <= 30 and price > 0')
    zones = d.location.value_counts().index[:12].tolist()
    d = d[d.location.isin(zones)].reset_index(drop=True)
    x = d[BASE].copy()
    x['relative_floor'] = d.level / d.levels
    x['area_per_room'] = d.square / d.rooms
    for z in zones:
        x[z] = (d.location == z).astype(int)
    groups = d[['location','rooms','level','levels','new_building']].copy()
    groups['area'] = d.square.round()
    return d, x, zones, pd.util.hash_pandas_object(groups, index=False).to_numpy()


def split(idx, groups, size, seed):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
                .split(idx, groups=groups[idx]))
    assert not set(groups[idx[a]]) & set(groups[idx[b]])
    return idx[a], idx[b]


def build(kind, depth):
    if kind == 'CatBoost':
        return CatBoostRegressor(depth=depth, iterations=120, learning_rate=.09, random_seed=52,
                                 thread_count=2, allow_writing_files=False, verbose=False)
    return XGBRegressor(max_depth=depth, n_estimators=120, learning_rate=.09,
                        n_jobs=2, random_state=52)


def run(path):
    d, x, zones, groups = load(path)
    y = d.price.to_numpy()
    pool, test = split(np.arange(len(d)), groups, .2, 52)
    train, val = split(pool, groups, .2, 53)
    results = dict(n=len(d), train=len(train), validation=len(val), test=len(test), tuning=[], metrics={})
    fitted = {}
    for kind in ['CatBoost','XGBoost']:
        choices = []
        for depth in [4, 6, 8]:
            model = build(kind, depth).fit(x.iloc[train], np.log(y[train]))
            mae = mean_absolute_error(y[val], np.exp(model.predict(x.iloc[val])))
            choices.append((mae, depth))
            results['tuning'].append([kind, depth, round(mae)])
        score, best = min(choices)
        fitted[kind] = build(kind, best).fit(x.iloc[pool], np.log(y[pool]))
    # Fixed serving family: symmetric trees can be evaluated without native packages.
    cat = fitted['CatBoost']
    predictions = {'Median': np.full(len(test), np.median(y[pool]))}
    for kind, model in fitted.items():
        predictions[kind] = np.exp(model.predict(x.iloc[test]))
    for name, p in predictions.items():
        errors = abs(p-y[test])
        results['metrics'][name] = dict(mae=round(errors.mean()), median=round(np.median(errors)),
                                        p90=round(np.quantile(errors,.9)), r2=round(r2_score(y[test], p),4))
    audit = d.iloc[test].copy()
    audit['predicted'] = predictions['CatBoost']
    audit['error'] = abs(audit.price - audit.predicted)
    results['zones'] = audit.groupby('location').agg(n=('price','size'),mae=('error','mean'),
                        median_price=('price','median')).round().astype(int).to_dict('index')
    shap = cat.get_feature_importance(Pool(x.iloc[test]), type='ShapValues', thread_count=2)
    np.testing.assert_allclose(shap.sum(axis=1), np.log(predictions['CatBoost']), atol=1e-6)
    results['shap'] = dict(zip(x.columns, np.abs(shap[:,:-1]).mean(axis=0).round(5).tolist()))
    results['example'] = dict(features=x.iloc[test[0]].tolist(), base=shap[0,-1],
                              effects=shap[0,:-1].tolist(), prediction=float(predictions['CatBoost'][0]))
    results['reference'] = dict(area_mean=float(x.iloc[pool].square.mean()), area_sd=float(x.iloc[pool].square.std()))
    cat.save_model('native.json', format='json')
    native = json.loads(Path('native.json').read_text())
    trees = []
    for t in native['oblivious_trees']:
        splits = [[s['float_feature_index'], s['border']] for s in (t['splits'] or [])]
        trees.append([splits,[round(v,9) for v in t['leaf_values']]])
    compact = dict(zones=zones, trees=trees, bias=native['scale_and_bias'][1][0])
    assert native['scale_and_bias'][0] == 1
    Path('public/model.json').write_text(json.dumps(compact, ensure_ascii=False,separators=(',',':')))
    from engine import predict
    exported = [predict(row.tolist()) for row in x.iloc[test].to_numpy()]
    np.testing.assert_allclose(exported, predictions['CatBoost'], atol=.1, rtol=0)
    Path('public/results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(results['n'], results['tuning'], results['metrics'])


if __name__ == '__main__':
    run(sys.argv[1])
