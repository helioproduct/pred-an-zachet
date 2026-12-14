"""Четыре проверки, без доступа к тестовым меткам при подборе порога."""
from pathlib import Path
from dataclasses import dataclass, asdict
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from baselines.v1 import replay

ROOT = Path(__file__).resolve().parents[1]
SENSORS = replay.SENSORS
BLOCKS = replay.cfg["feature_blocks"]
BUDGET = 20.0  # доля ложного времени в %, ограничение только при подборе
VAL = replay.cfg["validation_ids"]
BASE = ROOT / "baselines/v1"
ORIGINAL = replay.cfg["decision"]["threshold"]


def read_runs(data, names):
    return pd.concat([pd.read_csv(Path(data)/(name+".csv"), sep=";", parse_dates=["datetime"])
                      .assign(run_id=name) for name in names], ignore_index=True)


def dev_data(data):
    normal = read_runs(data, ["anomaly-free/anomaly-free"])
    normal = normal[normal.datetime <= pd.Timestamp(replay.cfg["train_last_time"])]
    val = read_runs(data, VAL)
    assert len(normal) == 8833 and len(val) == 13157
    return normal, val


def centered(data):
    # Прогрев причинный. В первую минуту берём накопленную медиану,
    # затем фиксируем её. Пропуски более 5 с сбрасывают только признаки окна.
    out = data.copy()
    for _, block in data.groupby("run_id", sort=False):
        t = (block.datetime-block.datetime.iloc[0]).dt.total_seconds()
        early = block.loc[t.lt(60), SENSORS]
        med = early.expanding().median().reindex(block.index).ffill()
        out.loc[block.index, SENSORS] = block[SENSORS] - med
    return out


def inputs(frame, relative):
    data = centered(frame) if relative else frame
    f = replay.features(data, 10)
    return f[BLOCKS]


def array_features(f, drop=None):
    return f.loc[:, f.columns.get_level_values(1) != drop].to_numpy()


def fit_model(x):
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    network = MLPRegressor(hidden_layer_sizes=(x.shape[1]//2,), activation="tanh",
                           random_state=42, max_iter=400, tol=1e-4, n_iter_no_change=12)
    with threadpool_limits(limits=1):
        network.fit(z, z)
    return dict(mean=scaler.mean_, scale=scaler.scale_, w1=network.coefs_[0],
                b1=network.intercepts_[0], w2=network.coefs_[1], b2=network.intercepts_[1])


def mse(x, weights):
    with threadpool_limits(limits=1):
        z = (x-weights["mean"])/weights["scale"]
        restored = np.tanh(z @ weights["w1"] + weights["b1"]) @ weights["w2"] + weights["b2"]
        return ((restored-z)**2).mean(axis=1)


def prepare(train, val):
    weights = {"base": dict(np.load(BASE/"weights.npz", allow_pickle=False))}
    scores = {"base": mse(array_features(inputs(val, False)), weights["base"])}
    x, new = inputs(train, True), inputs(val, True)
    for skip in [None, *SENSORS]:
        name = "relative" if skip is None else "omit_"+skip
        weights[name] = fit_model(array_features(x, skip))
        scores[name] = mse(array_features(new, skip), weights[name])
    return weights, scores


@dataclass(frozen=True)
class Method:
    name: str
    weights: str = "base"
    norm: bool = True
    smooth: bool = True
    adaptive: bool = False
    rule: str = "three"


def methods():
    return [
        Method("raw", norm=False, smooth=False), Method("smooth", norm=False),
        Method("norm", smooth=False), Method("v1"),
        Method("adaptive", adaptive=True), Method("relative", "relative"),
        *[Method("omit_"+s, "omit_"+s) for s in SENSORS],
        Method("hysteresis", rule="hyst"), Method("vote", rule="vote"),
        Method("rel_adapt", "relative", adaptive=True),
        Method("rel_hyst", "relative", rule="hyst"), Method("rel_vote", "relative", rule="vote"),
        Method("adapt_hyst", adaptive=True, rule="hyst"), Method("adapt_vote", adaptive=True, rule="vote"),
        Method("rel_adapt_hyst", "relative", adaptive=True, rule="hyst"),
        Method("rel_adapt_vote", "relative", adaptive=True, rule="vote"),
        *[Method("norm_" + weight + ("_adapt_" if adapt else "_") + rule,
                 weight, smooth=False, adaptive=adapt, rule=rule)
          for weight in ["base","relative"] for adapt in (False, True)
          for rule in ("three","hyst","vote") if (weight,adapt,rule) != ("base",False,"three")]]


def grid(method):
    # +∞ реализовано большим конечным числом, чтобы пороги хранились в JSON.
    if method.norm:
        cuts = np.r_[np.arange(-2, 4.01, .25), 5, 6, 8, 10, 15, 20, 30, 50, 75, 100]
    else:
        cuts = np.geomspace(.001, 10000, 120)
    return np.r_[cuts, 1e12]


def level_scale(values):
    level = np.median(values)
    width = max(1.4826*np.median(np.abs(values-level)), .1*np.std(values), 1e-8)
    return level, width


def moving_background(raw, filtered, time, reset, cuts):
    """Фон зависит от порога. Первый пересчёт через 10 с после прогрева."""
    past = np.searchsorted(time, 60)
    level, width = level_scale(raw[:past])
    state = np.full(len(cuts), level)
    spread = np.full(len(cuts), width)
    output = np.full((len(cuts), len(raw)), -np.inf)
    accepted = np.zeros_like(output, dtype=bool)
    accepted[:, :past] = True
    last, origin = 60, 0
    for i in range(past, len(raw)):
        if reset[i]:
            origin = i
            last = time[i]
        if time[i] - last >= 10:
            last = time[i]
            lo = max(origin, np.searchsorted(time, time[i]-120))
            which = np.flatnonzero(accepted[:, i-1] & (accepted[:, lo:i].sum(axis=1) >= 20))
            if len(which):
                sample = np.where(accepted[which, lo:i], raw[None, lo:i], np.nan)
                median = np.nanmedian(sample, axis=1)
                mad = np.nanmedian(np.abs(sample - median[:, None]), axis=1)
                state[which] = median
                spread[which] = np.maximum(1e-8, np.maximum(1.4826*mad, .1*np.nanstd(sample, axis=1)))
        output[:,i] = np.clip((filtered[i]-state)/spread, -100, 100)
        accepted[:,i] = output[:,i] < cuts
    return output


def traces(part, raw, method, cuts):
    time = (part.datetime-part.datetime.iloc[0]).dt.total_seconds().to_numpy()
    reset = replay.boundaries(part).to_numpy()
    early = time < 60
    filtered = raw.copy()
    if method.smooth:
        for indices in np.split(np.arange(len(part)), np.flatnonzero(reset)[1:]):
            s = pd.Series(raw[indices], index=part.datetime.iloc[indices])
            filtered[indices] = s.rolling("15s").median().to_numpy()
    if method.adaptive:
        values = moving_background(raw, filtered, time, reset, cuts)
    else:
        if method.norm:
            loc, scale = level_scale(raw[early])
            filtered = np.clip((filtered - loc) / scale, -100, 100)
        filtered[early] = -np.inf
        values = np.broadcast_to(filtered, (len(cuts),len(raw)))
    exceed = values >= cuts[:,None]
    active = np.zeros_like(exceed)
    for idx in np.split(np.arange(len(part)), np.flatnonzero(reset)[1:]):
        sub = exceed[:,idx].astype(np.int8)
        # Нулевое дополнение не переносит превышения через паузы.
        w = 5 if method.rule == "vote" else 3
        total = np.pad(sub, ((0,0),(w,0))).cumsum(axis=1)
        entered = (total[:, w:] - total[:, :-w]) >= 3
        if method.rule == "hyst":
            exits = values[:,idx] < cuts[:,None] - .5
            pos = np.arange(1, len(idx)+1)
            entered = (np.maximum.accumulate(entered*pos,axis=1) >
                       np.maximum.accumulate(exits*pos,axis=1))
        active[:,idx] = entered
    return values, active


def metrics(g, mask):
    """Строка на каждый порог. Метки используются только здесь."""
    y, reset, _, dt = replay.setup(g)
    start = replay.starts(mask, reset)
    event = np.flatnonzero(y)
    assert len(event) and np.all(np.diff(event)==1)
    first = event[0]
    hit = (start & y).any(axis=1)
    when = np.argmax(start & y, axis=1)
    time = (g.datetime-g.datetime.iloc[first]).dt.total_seconds().to_numpy()
    delay = np.where(hit, time[when], np.nan)
    tp = (mask & y).sum(axis=1)
    return pd.DataFrame(dict(precision=tp/np.maximum(mask.sum(axis=1), 1), recall=tp/y.sum(),
        F1=2*tp/(mask.sum(axis=1)+y.sum()), detected=hit.astype(int), delay_s=delay,
        hit30=(delay<=30).astype(int), hit60=(delay<=60).astype(int),
        early=(mask[:,first] & ~start[:,first]).astype(int),
        after_gap=bool(reset[first] and first>0), normal_s=dt[~y].sum(),
        false_starts=(start & ~y).sum(axis=1), false_s=(mask[:,~y]*dt[~y]).sum(axis=1)))


def summarize(rows):
    delay = rows.delay_s.dropna()
    return {**rows[["precision","recall","F1"]].mean().to_dict(),
            "n":len(rows), "events":int(rows.detected.sum()),"hit30":int(rows.hit30.sum()),
            "hit60":int(rows.hit60.sum()),"early":int(rows.early.sum()),
            "delay_s":delay.median() if len(delay) else np.nan,
            "p90_s":delay.quantile(.9) if len(delay) else np.nan,
            "false_per_h":3600*rows.false_starts.sum()/rows.normal_s.sum(),
            "false_pct":100*rows.false_s.sum()/rows.normal_s.sum()}


def cluster(name):
    if name in ("other/2","other/3","other/4"):
        return "other/2-4"
    if name in ("other/10","other/11"):
        return "other/10-11"
    return name


def threshold(table):
    g = table.groupby("threshold", sort=True)
    budget = g.false_s.sum()/g.normal_s.sum()*100
    rate = g.false_starts.sum()/g.normal_s.sum()*3600
    summary = pd.DataFrame({"F1":g.F1.mean(), "rate":rate, "pct":budget}).reset_index()
    valid = summary.loc[summary.pct <= BUDGET + 1e-12]
    return float(valid.sort_values(["F1","rate","threshold"], ascending=[False,True,False]).threshold.iloc[0])


def evaluate(frame, raw, method, cuts, keep_trace=False):
    rows, details = [], []
    for name, indices in frame.groupby("run_id").indices.items():
        part = frame.iloc[indices]
        values, mask = traces(part, raw[indices], method, cuts)
        result = metrics(part, mask)
        result["threshold"],result["method"] = cuts,method.name
        result["run_id"],result["fold"] = name,cluster(name)
        rows.append(result)
        if keep_trace:
            assert len(cuts)==1
            details.append(pd.DataFrame(dict(run_id=name,datetime=part.datetime.to_numpy(),
                anomaly=part.anomaly.to_numpy(), score=np.where(np.isfinite(values[0]), values[0],np.nan),
                alarm=mask[0].astype(int))))
    return pd.concat(rows,ignore_index=True), (pd.concat(details,ignore_index=True) if details else None)


def compare(val, scores):
    all_rows, held = [], []
    for method in methods():
        tab, _ = evaluate(val, scores[method.weights], method, grid(method))
        all_rows.append(tab)
        for name, block in tab.groupby("fold"):
            t = threshold(tab.loc[tab.fold != name])
            held.append(block.loc[block.threshold == t])
    detail = pd.concat(held,ignore_index=True)
    comparison = pd.DataFrame([dict(method=name, **summarize(block))
                               for name,block in detail.groupby("method", sort=False)])
    ref = comparison.loc[comparison.method.eq("v1")].iloc[0]
    eligible = comparison.loc[~comparison.method.str.startswith("omit_") &
                             (comparison.events>=ref.events) & (comparison.hit60>=ref.hit60) &
                             (comparison.false_pct<=BUDGET)]
    chosen = ("v1" if eligible.empty else
              eligible.sort_values(["F1","false_per_h","method"],ascending=[False,True,True]).method.iloc[0])
    full = pd.concat(all_rows,ignore_index=True)
    return comparison, detail, full, chosen, threshold(full.loc[full.method==chosen])


def validation(train, val):
    """Rebuild the complete comparison using only train/validation."""
    assert sorted(val.run_id.unique()) == VAL
    assert len(train)==8833 and train.run_id.eq("anomaly-free/anomaly-free").all()
    weights, scores = prepare(train, val)
    comparison, detail, grid_rows, name, cut = compare(val, scores)
    return weights, scores, comparison, detail, grid_rows, name, cut


def by_subset(rows):
    subsets = {"all": rows, "no_gap": rows.loc[~rows.after_gap]}
    subsets.update({group:g for group,g in rows.groupby(rows.run_id.str.split("/").str[0])})
    return pd.DataFrame([dict(group=name, **summarize(g)) for name,g in subsets.items() if len(g)])


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def verify_cv(val, scores, compare_rows, held, full, selected, t):
    assert held.fold.nunique()==9 and len(held)==12*len(methods())
    assert held.groupby(["method","run_id"]).size().eq(1).all()
    cols = ["datetime",*SENSORS]
    for name,group in val.groupby(val.run_id.map(cluster)):
        rest=val.loc[val.run_id.map(cluster).ne(name)]
        assert group.merge(rest,on=cols).empty
    for method in methods():
        tab = full.loc[full.method==method.name]
        for fold in held.fold.unique():
            other=tab.loc[tab.fold!=fold]
            rows=held.loc[held.method.eq(method.name) & held.fold.eq(fold)]
            assert rows.threshold.eq(threshold(other)).all()
    ref,_ = evaluate(val,scores["base"],Method("v1"),np.array([ORIGINAL]))
    frozen=pd.read_csv(BASE/"calibrated_by_run.csv")
    for field in ["precision","recall","F1","detected","delay_s","false_starts","normal_s","false_s"]:
        np.testing.assert_allclose(ref[field], frozen[field],atol=1e-9)
    chosen=next(v for v in methods() if v.name==selected)
    rows,_=evaluate(val,scores[chosen.weights],chosen,np.array([t]))
    assert summarize(rows)["false_pct"] <= BUDGET+1e-9
    # Переоценка с одним порогом должна совпадать с векторным перебором.
    lookup=full.loc[full.method.eq(selected) & full.threshold.eq(t)]
    np.testing.assert_allclose(rows.F1,lookup.F1)
    return chosen


def lock_validation(data, out):
    """Freeze a completed experiment. Do not modify a prior lock."""
    lock = out/"locked.json"
    if lock.exists():
        raise FileExistsError(lock)
    train,val=dev_data(data)
    weights,scores,c,d,full,selected,t=validation(train,val)
    method=verify_cv(val,scores,c,d,full,selected,t)
    pd.testing.assert_frame_equal(c,pd.read_csv(out/"cv.csv"),atol=1e-9,rtol=1e-9)
    pd.testing.assert_frame_equal(d,pd.read_csv(out/"cv_runs.csv"),atol=1e-9,rtol=1e-9)
    for name,w in weights.items():
        path=out/"weights"/(name+".npz")
        if path.exists():
            with np.load(path) as saved:
                for key in w:
                    np.testing.assert_allclose(w[key],saved[key],atol=1e-10)
        else:
            np.savez_compressed(path,**w)
    chosen=d.loc[d.method.eq(selected)]
    by_subset(chosen).to_csv(out/"cv_selected_groups.csv",index=False)
    _,tr=evaluate(val,scores[method.weights],method,np.array([t]),True)
    tr.to_csv(out/"val_trace.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    d.groupby(["method","fold"],as_index=False).threshold.first().to_csv(out/"fold_thresholds.csv",index=False)
    weights_file=out/"weights"/(method.weights+".npz")
    files=[ROOT/"scripts/experiments.py",BASE/"replay.py",BASE/"config.json",ROOT/"data_manifest.json",
           ROOT/"requirements.txt",out/"protocol.md",out/"cv.csv",out/"cv_runs.csv",weights_file]
    record=dict(method=asdict(method),threshold=t,weight_file=str(weights_file.relative_to(ROOT)),
                trained_on=8833,validation=VAL,folds=9,budget_pct=BUDGET,window_seconds=10,
                calibration_seconds=60, tested_variants=len(methods()),seed=42,
                hashes={str(f.relative_to(ROOT)):digest(f) for f in files})
    lock.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Зафиксировано",selected,t,"sha256",digest(lock))
