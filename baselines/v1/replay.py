"""Независимая проверка v1 на 12 запусках. Обучение и подбор порога не выполняются."""
from pathlib import Path
import json
import sys
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
SENSORS = cfg["sensors"]

# Функции сохранены из ноутбука для воспроизведения версии 1.

def boundaries(frame):
    step = frame.datetime.diff().dt.total_seconds()
    return frame.run_id.ne(frame.run_id.shift()) | step.gt(5)

def features(frame, seconds):
    blocks = []
    for _, block in frame.groupby(boundaries(frame).cumsum(), sort=False):
        x = block.set_index("datetime")[SENSORS]
        history = x.rolling(f"{seconds}s", closed="left", min_periods=1)
        lag = x.shift().fillna(x)
        mean = history.mean().fillna(x)
        sd = history.std(ddof=0).fillna(0)
        med = history.median().fillna(x)
        q25 = history.quantile(.25).fillna(x)
        rate = x.diff().div(x.index.to_series().diff().dt.total_seconds(), axis=0).fillna(0)
        part = pd.concat({"raw": x, "lag": lag, "rate": rate, "mean": mean, "sd": sd,
                          "q25": q25, "delta": x - med, "spread": med - q25}, axis=1)
        part.index = block.index
        blocks.append(part)
    result = pd.concat(blocks)
    assert result.index.equals(frame.index) and np.isfinite(result.values).all()
    return result

def confirmed(score, frame, k):
    # Сравнение минимума последних k оценок с порогом даёт k превышений подряд.
    values = np.asarray(score, dtype=float)
    left = boundaries(frame).to_numpy()
    result = values.copy()
    for lag in range(1, k):
        result[lag:] = np.minimum(result[lag:], values[:-lag])
    age = np.arange(len(frame))
    age -= np.maximum.accumulate(np.where(left, age, 0))
    result[age < k-1] = -np.inf
    return result

def setup(frame):
    y = frame.anomaly.to_numpy(bool)
    new = boundaries(frame).to_numpy()
    ix = np.flatnonzero(frame.run_id.ne(frame.run_id.shift()))
    assert len(ix) == frame.run_id.nunique()
    dt = -frame.datetime.diff(-1).dt.total_seconds().fillna(0).to_numpy()
    dt[np.r_[new[1:], True]] = 0
    return y, new, ix, dt

def starts(active, reset):
    return active & (reset | ~np.roll(active, 1, axis=-1))

def per_run_metrics(frame, score, k, threshold):
    y, reset, ix, dt = setup(frame)
    alarm = confirmed(score, frame, k) >= threshold
    begin = starts(alarm, reset)
    rows = []
    for lo, hi in zip(ix, np.r_[ix[1:], len(y)]):
        sl = slice(lo, hi)
        true, pred = y[sl], alarm[sl]
        event = np.flatnonzero(true)
        assert len(event) and np.all(np.diff(event) == 1)
        found = np.flatnonzero(begin[sl] & true)
        start = event[0]
        times = frame.datetime.iloc[sl]
        delay = (times.iloc[found[0]]-times.iloc[start]).total_seconds() if len(found) else np.nan
        tp = (true & pred).sum()
        rows.append(dict(run_id=frame.run_id.iloc[lo], precision=tp/max(1,pred.sum()),
                         recall=tp/true.sum(), F1=f1_score(true,pred),
                         AP=average_precision_score(true,score[sl]), detected=int(len(found)>0),
                         delay_s=delay, after_gap=bool(reset[lo+start] and start>0),
                         false_starts=(begin[sl] & ~true).sum(), normal_s=dt[sl][~true].sum(),
                         false_s=dt[sl][pred & ~true].sum()))
    return pd.DataFrame(rows)

def summarize(metrics):
    return {**metrics[["precision", "recall", "F1", "AP"]].mean().to_dict(),
            "events": int(metrics.detected.sum()), "delay_s": metrics.delay_s.dropna().median(),
            "p90_s": metrics.delay_s.dropna().quantile(.9),
            "false_per_h": 3600*metrics.false_starts.sum()/metrics.normal_s.sum(),
            "false_pct": 100*metrics.false_s.sum()/metrics.normal_s.sum()}

def calibrate(frame, values):
    result = pd.Series(index=frame.index, dtype=float)
    source = pd.Series(values, index=frame.index)
    for _, part in frame.groupby("run_id", sort=False):
        warmup = (part.datetime - part.datetime.iloc[0]).dt.total_seconds() < 60
        base = source.loc[part.index[warmup]]
        level = base.median()
        width = max(1.4826 * (base - level).abs().median(), base.std(ddof=0) * .1, 1e-8)
        for _, block in part.groupby(boundaries(part).cumsum(), sort=False):
            raw_score = pd.Series(source.loc[block.index].values, index=block.datetime)
            smoothed = raw_score.rolling("15s").median()
            result.loc[block.index] = ((smoothed - level)/width).clip(-100, 100).values
        result.loc[part.index[warmup]] = -101
    return result.to_numpy()


def main(data):
    manifest = json.loads((BASE / "validation_inputs.json").read_text(encoding="utf-8"))
    records = []
    for run in cfg["validation_ids"]:
        file = data / (run + ".csv")
        if hashlib.sha256(file.read_bytes()).hexdigest() != manifest[run + ".csv"]:
            raise ValueError(f"Изменились исходные данные {run}")
        records.append(pd.read_csv(file, sep=";", parse_dates=["datetime"]).assign(run_id=run))
    val = pd.concat(records, ignore_index=True)
    x = features(val, cfg["feature_window_seconds"])[cfg["feature_blocks"]].to_numpy()
    with np.load(BASE / cfg["weights"], allow_pickle=False) as weights:
        z = (x - weights["mean"]) / weights["scale"]
        hidden = np.tanh(z @ weights["w1"] + weights["b1"])
        loss = (hidden @ weights["w2"] + weights["b2"] - z)**2

    values = calibrate(val, loss.mean(axis=1))
    k = cfg["decision"]["k"]
    threshold = cfg["decision"]["threshold"]
    observed = per_run_metrics(val, values, k, threshold)
    expected = pd.read_csv(BASE / "calibrated_by_run.csv")
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False, atol=1e-9, rtol=1e-9)
    for name, number in summarize(observed).items():
        np.testing.assert_allclose(number, cfg["decision"][name], atol=1e-9, rtol=1e-9)

    active = confirmed(values, val, k) >= threshold
    onset = starts(active, boundaries(val).to_numpy())
    rows = []
    for name, sub in val.groupby("run_id"):
        first = sub.index[sub.anomaly.eq(1)][0]
        before = sub.index[sub.index < first]
        past = before[onset[before]]
        lead = ((val.datetime.iloc[first] - val.datetime.iloc[past[-1]]).total_seconds()
                if active[first] and len(past) else np.nan)
        normal = sub.index[sub.anomaly.eq(0)]
        idx = normal[active[normal]]
        cost = loss[idx].reshape(-1, 7, 8).sum(axis=(0, 1))
        warmup = (sub.datetime - sub.datetime.iloc[0]).dt.total_seconds() < 60
        rows.append([name, lead, len(idx), SENSORS[cost.argmax()], cost.max()/cost.sum(),
                     loss[sub.index[warmup]].mean()])
    reference = pd.read_csv(BASE / "diagnostics.csv")
    pd.testing.assert_frame_equal(pd.DataFrame(rows, columns=reference.columns), reference,
                                  check_dtype=False, atol=1e-9, rtol=1e-9)
    print(f"v1: {len(observed)} опытов, F1 = {observed.F1.mean():.6f}, "
          f"найдено событий: {observed.detected.sum()}. Все проверки пройдены.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE.parents[2] / "TASK")
