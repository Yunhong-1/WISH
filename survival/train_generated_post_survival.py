"""Pre+Virtual post: fit regimen-specific survival models or compare paired WISH predictions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

if not __package__:  # Also allow: python survival/<entry>.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "survival"
from .dataset import ARMS, Cases, fit_scaler, read_survival_manifest
from .rmst import compare, fit_baseline, predict_curve


def model_for(device, imaging):
    from .model import SurvivalModel
    return SurvivalModel(pre_only=imaging == "pre").to(device)


def model_directory(args):
    root = Path(args.models)
    return root if args.imaging == "pre-virtual" else root / args.imaging


def event_batches(rows, rng, size=4):
    events = [i for i,r in enumerate(rows) if int(r["event"])==1]
    if not events:
        raise ValueError("Cannot train with no observed events")
    order = rng.permutation(len(rows)).tolist()
    for j in range(0, len(order), size):
        batch = order[j:j+size]
        if not any(i in events for i in batch):
            event = int(rng.choice(events))
            if len(batch)==size:
                batch[-1] = event
            else:
                batch.append(event)
        if len(batch)==1:
            batch.append(next(i for i in order if i!=batch[0]))
        yield batch


def scores(net, cases, device):
    net.eval()
    result = []
    with torch.no_grad():
        for batch in DataLoader(cases, batch_size=1, shuffle=False):
            item = batch[0] if cases.labelled else batch
            result.extend(net(**{k:v.to(device) for k,v in item.items()}).cpu().tolist())
    return result


def labels(rows):
    t = np.array([float(r["os_months"]) for r in rows])
    e = np.array([int(r["event"]) for r in rows])
    if not (np.isfinite(t).all() and (t>0).all() and np.isin(e,[0,1]).all()):
        raise ValueError("Invalid OS months or event indicator")
    if not any((t>te).any() for te in t[e==1]):
        raise ValueError("Cohort has no comparable survival pairs")
    return t,e


def fit_arm(arm, rows, args, device):
    from .model import cox_ph_loss, pairwise_ranking_loss, concordance_index
    groups = [[r for r in rows if r["split"]==s and r["received"]==arm]
              for s in ("train","internal_validation")]
    train, val = groups
    t,e = labels(train)
    vt,ve = labels(val)
    scaler = fit_scaler(train)
    tc, vc = [Cases(rs, arm, args.generated, scaler, True, imaging=args.imaging) for rs in groups]
    torch.manual_seed(args.seed + ARMS.index(arm))
    rng = np.random.default_rng(args.seed + ARMS.index(arm))
    net = model_for(device, args.imaging)
    opt = torch.optim.AdamW(net.get_param_groups(lr=1e-5, encoder_lr_mult=.2))
    best, stale = -float("inf"), 0
    dst = model_directory(args) / (arm+".pt")
    for epoch in range(1,131):
        net.train()
        for item, times, events in DataLoader(tc, batch_sampler=list(event_batches(train,rng))):
            opt.zero_grad(set_to_none=True)
            risk = net(**{k:v.to(device) for k,v in item.items()})
            times,events = times.to(device),events.to(device)
            loss = cox_ph_loss(risk,times,events) + .2*pairwise_ranking_loss(risk,times,events)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite survival loss")
            loss.backward()
            opt.step()
        ci = concordance_index(np.asarray(scores(net,vc,device)), vt, ve)
        if ci > best:
            best,stale = ci,0
            torch.save(dict(arm=arm, imaging=args.imaging, model=net.state_dict(), scaler=scaler,
                            epoch=epoch, c_index=ci),dst)
        else:
            stale += 1
        print(f"{arm} epoch={epoch} validation_c={ci:.4f}", flush=True)
        if stale >= 20:
            break
    ck = torch.load(dst, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["model"])
    ck["baseline"] = fit_baseline(t,e,scores(net,tc,device))
    torch.save(ck,dst)


def predict(rows, args, device):
    paths = {arm: model_directory(args) / (arm+".pt") for arm in ARMS}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{args.imaging} requires both trained regimen models; missing: " + ", ".join(missing))
    if paths[ARMS[0]].samefile(paths[ARMS[1]]):
        raise ValueError("Two distinct regimen checkpoints are required, not two links to one file")
    virtual = args.imaging == "pre-virtual"
    result = [dict(patient_id=r["patient_id"], received=r["received"]) for r in rows]
    for arm in ARMS:
        ck = torch.load(paths[arm], map_location="cpu", weights_only=True)
        # Older virtual-CT checkpoints do not carry an imaging tag.
        if (ck.get("arm") != arm or ck.get("imaging", "pre-virtual") != args.imaging
                or not all(k in ck for k in ("model","scaler","baseline"))):
            raise ValueError(f"{paths[arm]}: expected {args.imaging} checkpoint for {arm}")
        indices = [i for i,r in enumerate(rows) if virtual or r["received"] == arm]
        if not indices:
            continue
        net = model_for(device, args.imaging)
        net.load_state_dict(ck["model"])
        cases = Cases([rows[i] for i in indices], arm, args.generated, ck["scaler"], False, imaging=args.imaging)
        for i, risk in zip(indices, scores(net, cases, device)):
            if virtual:
                result[i].setdefault("curves", {})[arm] = dict(score=risk, **predict_curve(ck["baseline"],risk))
            else:
                result[i].update(imaging=args.imaging, score=risk)
        del net, ck
    if virtual:
        for item in result:
            item.update(compare(item["curves"], item["received"]))
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


def run_survival(imaging, description, argv=None):
    """The entry script fixes the CT source; all three use the same training and validation."""
    p = argparse.ArgumentParser(description=description)
    p.set_defaults(imaging=imaging, generated=None)
    p.add_argument("mode",choices=("fit","predict"))
    for name in ("manifest","models"):
        p.add_argument("--"+name,required=True)
    if imaging == "pre-virtual":
        p.add_argument("--generated", required=True, help="Directory of regimen-specific virtual CTs")
    p.add_argument("--output", help="Prediction JSON: " + (
        "paired WISH estimates" if imaging == "pre-virtual" else "risk under the received regimen"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",default=123,type=int)
    args = p.parse_args(argv)
    rows = read_survival_manifest(args.manifest, fit=args.mode == "fit", imaging=args.imaging)
    if args.mode=="fit":
        root=model_directory(args)
        root.mkdir(parents=True, exist_ok=True)
        if any((root/(a+".pt")).exists() for a in ARMS):
            p.error("Use a new model directory to avoid mixing training runs")
        for arm in ARMS:
            fit_arm(arm,rows,args,torch.device(args.device))
    else:
        if not args.output:
            p.error("predict requires --output")
        predict(rows,args,torch.device(args.device))


def main(argv=None):
    run_survival("pre-virtual", __doc__, argv)


if __name__=="__main__":
    main()
