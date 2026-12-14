"""Run with python -m scripts.check_experiments from the repository root."""
import numpy as np
import pandas as pd
from scripts.experiments import Method, traces, metrics, inputs, SENSORS


def checks():
    seconds = np.arange(310)
    frame=pd.DataFrame({"datetime":pd.to_datetime(seconds,unit="s"),"run_id":"x",
                        "anomaly":((seconds>=80)&(seconds<200)).astype(int)})
    for s in SENSORS:
        frame[s]=np.sin(seconds/7.)
    values=np.ones(len(frame))
    values[80:90]=4
    values[90:95]=2.7
    values[95:]=2
    cutoff=np.array([3.])
    def alarms(rule, x, g=frame):
        return traces(g,x,Method("demo",norm=False,smooth=False,rule=rule),cutoff)[1][0]
    assert np.array_equal(np.where(alarms("hyst",values))[0],np.arange(82,95))
    assert np.array_equal(np.where(alarms("three",values))[0],np.arange(82,90))
    pulses=np.zeros(len(frame))
    pulses[[80,82,84]]=4
    assert np.array_equal(np.where(alarms("vote",pulses))[0],[84])
    gap=frame.copy()
    gap.loc[82:,"datetime"]+=pd.Timedelta(seconds=10)
    assert np.where(alarms("three",values,gap))[0][0]==84
    assert metrics(frame,alarms("three",values)[None,:]).delay_s[0]==2
    assert metrics(frame,np.ones((1,len(frame)),bool)).detected[0]==0
    changed=frame.copy()
    changed.loc[170:,SENSORS]+=200
    pd.testing.assert_frame_equal(inputs(frame,True).iloc[:170],inputs(changed,True).iloc[:170])
    for adaptive in (False,True):
        for rule in ("three","hyst","vote"):
            m=Method("probe", adaptive=adaptive, rule=rule)
            raw=(1.1+np.sin(seconds/8.))
            altered=raw.copy()
            altered[170:]+=10
            a,b=traces(frame,raw,m,cutoff)
            c,d=traces(changed,altered,m,cutoff)
            assert np.allclose(a[:,:170],c[:,:170]) and np.array_equal(b[:,:170],d[:,:170])
            assert not b[:,:60].any()
    print("Пройдены проверки причинности, сброса, прогрева, гистерезиса, голосования и событий.")


if __name__=="__main__":
    checks()
