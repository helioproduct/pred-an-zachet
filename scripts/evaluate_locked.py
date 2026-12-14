"""One explicit evaluation of the frozen configuration in a new output folder."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from scripts import experiments as ex


def run(data, folder):
    lock=ex.ROOT/"results/v2/locked.json"
    config=json.loads(lock.read_text())
    for name,h in config["hashes"].items():
        if ex.digest(ex.ROOT/name)!=h:
            raise ValueError(f"Изменён зафиксированный файл {name}")
    spec=ex.Method(**config["method"])
    weights=dict(np.load(ex.ROOT/config["weight_file"], allow_pickle=False))
    inputs=json.loads((ex.ROOT/"data_manifest.json").read_text())
    names=sorted(set(f[:-4] for f in inputs)-set(config["validation"])-{"anomaly-free/anomaly-free"})
    assert len(names)==22
    folder.mkdir(parents=True, exist_ok=False)
    log=dict(utc=datetime.now(timezone.utc).isoformat(),lock_sha256=ex.digest(lock),test_runs=names)
    def record():
        (folder/"run.json").write_text(json.dumps(log,indent=2,ensure_ascii=False)+"\n")
    record()
    for name in names:
        key=name+".csv"
        if ex.digest(data/key)!=inputs[key]:
            raise ValueError(f"Изменился файл {key}")
    frame=ex.read_runs(data,names)
    assert len(frame)==24244
    X=ex.inputs(frame[["run_id","datetime",*ex.SENSORS]],spec.weights!="base")
    error=ex.mse(ex.array_features(X),weights)
    rows,trace=ex.evaluate(frame,error,spec,np.array([config["threshold"]]),True)
    trace["error"]=error
    trace["changepoint"]=frame.changepoint
    trace["shared"]=frame.duplicated(["datetime",*ex.SENSORS],keep=False)
    trace.to_csv(folder/"trace.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    for name,g in trace.groupby("run_id"):
        use=rows.run_id.eq(name)
        np.testing.assert_allclose(f1_score(g.anomaly,g.alarm),rows.loc[use,"F1"].iloc[0])
        rows.loc[use,"AP"]=average_precision_score(g.anomaly,g.score.fillna(-101))
        clean=g.loc[~g.shared]
        rows.loc[use,"F1_unique"]=f1_score(clean.anomaly,clean.alarm,zero_division=0)
        rows.loc[use,"warmup_anomaly"]=int(g.loc[g.score.isna(),"anomaly"].sum())
    rows.to_csv(folder/"runs.csv",index=False)
    groups=ex.by_subset(rows)
    groups.to_csv(folder/"groups.csv",index=False)
    log.update(status="complete",output_sha256={p.name:ex.digest(p) for p in folder.glob("*.csv*")})
    record()
    print(groups.round(3).to_string(index=False))
    print(rows[["run_id","F1","detected","delay_s","after_gap","false_starts","false_s"]].round(3).to_string(index=False))
    print(rows[["F1_unique","AP","warmup_anomaly"]].mean())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ex.ROOT.parent/"TASK")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.data,args.output)
