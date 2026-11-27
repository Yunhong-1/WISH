"""Breslow baseline fitted on factual training predictions; exact step-function RMST."""
import numpy as np


def fit_baseline(time, event, score):
    t, e, r = [np.asarray(v, dtype=float) for v in (time,event,score)]
    if t.ndim != 1 or t.shape != e.shape or t.shape != r.shape or not t.size:
        raise ValueError("Expected one time, event and risk per training patient")
    if not (np.isfinite(t).all() and np.isfinite(r).all() and (t>0).all()
            and np.isin(e,[0,1]).all() and e.any()):
        raise ValueError("Invalid survival calibration cohort")
    center = float(r.mean())
    r = r-center
    times = np.unique(t[e==1])
    log_increments = [float(np.log(np.count_nonzero((t==s)&(e==1))) - np.logaddexp.reduce(r[t>=s])) for s in times]
    return dict(times=times.tolist(), log_increments=log_increments, center=center,
                last_followup=float(t.max()))


def predict_curve(baseline, score, horizon=36.):
    if not np.isfinite(score) or not 0 < horizon <= baseline["last_followup"]:
        raise ValueError("Nonfinite score or RMST horizon outside training follow-up")
    times, survival = [0.], [1.]
    log_h = -np.inf
    for t, d in zip(baseline["times"],baseline["log_increments"]):
        if t > horizon:
            break
        log_h = np.logaddexp(log_h,d)
        value = log_h + score - baseline["center"]
        times.append(t)
        survival.append(float(np.exp(-np.exp(min(value, 10.)))))
    area = float(np.dot(np.diff(times+[horizon]),survival))
    if times[-1] < horizon:
        times.append(horizon)
        survival.append(survival[-1])
    return dict(time_months=times, survival=survival, rmst_months=area)


def compare(curves, received=None):
    arms = ("TACE","TACE_ICI")
    values = [curves[a]["rmst_months"] for a in arms]
    decision = "tie" if values[0] == values[1] else arms[int(values[1]>values[0])]
    if received is None:
        return {"recommendation": decision}
    if received not in arms:
        raise ValueError("Expected the actual received regimen for the directional contrast")
    i = arms.index(received)
    return {"delta_alternative_minus_received": values[1-i]-values[i], "recommendation": decision}
