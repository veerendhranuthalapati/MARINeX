"""Fail-closed campaign gates and serial queue; no metric calculations."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ml.training.retrain_runtime import JobLock, alive, atomic_json, detached, utcnow

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/"experiments/real_s1"
PY = ROOT/".venv312/Scripts/python.exe"


def read_json(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8-sig")) if Path(path).exists() else default


def sampling_values(record):
    draws = record["by_class_draw"]
    classes = {c:sum(v["crops"] for k,v in draws.items() if k.startswith(c+"/")) for c in ("oil","lookalike","no_oil")}
    return dict(total_crops=record["crops"],
                crops_hard_negative=sum(v["crops"] for k,v in draws.items() if k.endswith("/hard_negative")),
                crops_lookalike=classes["lookalike"], crops_oil=classes["oil"], crops_no_oil=classes["no_oil"],
                positive_fraction=record["positive_pixel_fraction"],
                zero_overlap_blob_crop_share=record.get("zero_overlap_blob_crop_share"),
                oil_positive_window_fraction=draws.get("oil/positive_window",{}).get("crops",0)/max(classes["oil"],1))


def sampling_gate(directory):
    directory=Path(directory)
    expected=read_json(directory/"expected_sampling.json")
    records=[read_json(directory/f"logs/sampling_epoch_{e:02d}.json") for e in (1,2)]
    if not expected or not all(records): return None
    values=[sampling_values(r) for r in records]
    failures, comparisons=[],[]
    for key,spec in expected["intervals"].items():
        lo,hi=spec["interval_99_9"]
        ok=all(v.get(key) is not None and lo<=v[key]<=hi for v in values)
        comparisons.append(dict(quantity=key,expected=[lo,hi],epoch1=values[0].get(key),epoch2=values[1].get(key),
                                pass_interval=ok,used_as_gate=expected["simulation_trustworthy_as_gate"]))
        if expected["simulation_trustworthy_as_gate"] and not ok: failures.append(key+"_interval")
    if not all(0<v["oil_positive_window_fraction"]<1 for v in values): failures.append("all_one_branch")
    hn_change=abs(values[1]["crops_hard_negative"]-values[0]["crops_hard_negative"])/max(values[0]["crops_hard_negative"],1)
    pos_change=abs(values[1]["positive_fraction"]-values[0]["positive_fraction"])
    if hn_change>=.10: failures.append("hard_negative_flip")
    if pos_change>=.005: failures.append("positive_fraction_flip")
    return dict(pass_sampling=not failures,failures=failures,comparisons=comparisons,
                hard_negative_relative_change=hn_change,positive_fraction_change=pos_change)


def health_gate(directory):
    directory=Path(directory)
    result=sampling_gate(directory)
    metrics=read_json(directory/"metrics.json",{})
    epochs=metrics.get("epochs",[])
    timing_warnings=[]
    for row in epochs[:2]:
        if row["epoch_seconds"]>2600: timing_warnings.append(f"epoch{row['epoch']}_train_slow")
        if row.get("val_seconds",0)>900: timing_warnings.append(f"epoch{row['epoch']}_val_slow")
    if result is None: result={"pass_sampling":None,"failures":[],"comparisons":[]}
    sampling_failures=list(result.get("failures") or [])
    result["sampling_failures"]=sampling_failures
    result["timing_warnings"]=timing_warnings
    result["failures"]=sampling_failures
    result.update(timing=epochs[:2],complete=len(epochs)>=2,checked_at=utcnow())
    result["passed"]=bool(result["complete"] and result["pass_sampling"])
    stop_path=directory/"STOP"
    if sampling_failures:
        stop_path.write_text("Sampling gate failed: "+", ".join(sampling_failures))
    elif stop_path.exists() and stop_path.read_text(encoding="utf-8").startswith("Gate failed:"):
        stop_path.unlink()
    if result["complete"] or sampling_failures or timing_warnings:
        atomic_json(directory/"epoch2_gate.json",result)
    return result


def live_gpu_owner():
    owner=read_json(RUNS/".retrain_v2_gpu.lock")
    return owner if owner and alive(owner["pid"]) else None


def queue_loop():
    dr=Path(os.environ.get("MARINEX_DATA_ROOT",str(Path.home()/"marinex_data")))/"_retrain_v2"
    path=RUNS/"retrain_queue.json"
    with JobLock(RUNS/".retrain_v2_queue.lock","retrain_v2_queue.py"):
        state=read_json(path) or dict(jobs=[dict(job=j,status="pending",start=None,end=None,exit_code=None) for j in ["R1","a2_eval","R2","R3","R0"]])
        state["pid"]=os.getpid(); state["updated"]=utcnow(); atomic_json(path,state)
        for job in state["jobs"]:
            if job["status"]=="completed": continue
            if job["status"] in ("failed","halted"):
                print("Queue halted:",job,flush=True); return
            if (RUNS/"STOP_QUEUE").exists():
                state["halt_reason"]="STOP_QUEUE before next job"; atomic_json(path,state); return
            if shutil.disk_usage(RUNS).free<8*1024**3:
                state["halt_reason"]="Disk below 8 GiB"; atomic_json(path,state); return
            tag=job["job"]
            if tag in ("R2","R3","R0") and (RUNS/"HOLD_BEFORE_R2").exists():
                job.update(status="halted",end=utcnow(),exit_code=91,
                         reason="HOLD_BEFORE_R2 present; refusing %s (queue tail frozen)" % tag)
                state["halt_reason"]=job["reason"]; atomic_json(path,state); return
            if tag=="R2":
                r1=read_json(RUNS/"v2_R1/metrics.json",{})
                r1eval=read_json(dr/"R1_eval_v2.json",{})
                a2=read_json(dr/"a2_best_ep12_eval_v2.json",{})
                healthy=(RUNS/"v2_R1/DONE").exists() and r1.get("best",{}).get("epoch",0)>=1
                healthy=healthy and read_json(RUNS/"v2_R1/epoch2_gate.json",{}).get("passed") and r1eval.get("complete") and a2.get("a2_gate",{}).get("passed")
                import math
                healthy=healthy and all(math.isfinite(float(r[k])) for r in r1.get("epochs",[]) for k in ("train_loss","train_dice","val_seconds"))
                if not healthy:
                    job.update(status="halted",end=utcnow(),exit_code=87,reason="R1 health/final harness/a2 gate failed")
                    atomic_json(path,state); return
            job.update(status="running",start=job["start"] or utcnow()); atomic_json(path,state)
            if tag=="a2_eval":
                rc=run_eval("20261105_a2_hardneg_seed42",dr/"a2_best_ep12_eval_v2.json",dr/"a2_per_scene.jsonl",job,path,state,a2=True)
            else:
                directory=RUNS/("v2_"+tag)
                rc=run_training(tag,directory,job,path,state,dr)
                if rc==0 and tag=="R1":
                    rc=run_eval("v2_R1",dr/"R1_eval_v2.json",dr/"R1_per_scene.jsonl",job,path,state)
            job.update(status="completed" if rc==0 else "failed",exit_code=rc,end=utcnow())
            state["updated"]=utcnow(); atomic_json(path,state)
            if rc: return
            if (RUNS/"STOP_QUEUE").exists():
                state["halt_reason"]="STOP_QUEUE after current job"; atomic_json(path,state); return


def run_training(tag,directory,job,path,state,dr):
    if (directory/"STOP").exists(): return 85
    pidfile=dr/f"v2_{tag}_supervisor_outer.pid"
    supervisor=int(pidfile.read_text().strip()) if pidfile.exists() else 0
    if not alive(supervisor) and not (directory/"DONE").exists():
        while live_gpu_owner(): time.sleep(15)
        ck=list((directory/"checkpoints").glob("*.pt")) if (directory/"checkpoints").exists() else []
        # Only a queue-owned previous attempt may resume; never overwrite checkpoints.
        if ck and not job.get("launched_by_queue") and tag!="R1": return 88
        if directory.exists() and not ck and (directory/"config.yaml").exists(): return 86
        command=["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",str(ROOT/"scripts/launch_retrain_v2_run.ps1"),"-Run",tag]
        if ck: command.append("-Resume")
        rc=subprocess.run(command,cwd=str(ROOT),capture_output=True,text=True).returncode
        if rc: return rc
        job["launched_by_queue"]=True; atomic_json(path,state)
        supervisor=int(pidfile.read_text().strip())
    while alive(supervisor) or (live_gpu_owner() or {}).get("job")=="v2_"+tag:
        if tag=="R1": health_gate(directory)
        time.sleep(15)
    if not (directory/"DONE").exists(): return 1
    if tag=="R1" and not health_gate(directory)["passed"]: return 87
    return 0


def run_eval(experiment,out,jsonl,job,path,state,a2=False):
    previous=read_json(out,{})
    if previous.get("complete"): return 0 if not a2 or previous.get("a2_gate",{}).get("passed") else 89
    while live_gpu_owner(): time.sleep(15)
    command=[str(PY),"-u",str(ROOT/"scripts/retrain_eval.py"),"--experiment",experiment,"--durable",
             "--out",str(out),"--per-scene",str(jsonl)]
    if a2: command.append("--check-a2")
    for attempt in range(3):
        process=detached(command,out.with_suffix(".log"),cwd=str(ROOT))
        job.update(evaluator_pid=process.pid,evaluator_attempt=attempt+1); atomic_json(path,state)
        rc=process.wait()
        if rc==0: return 0
        if rc in (73,89): return rc
        if attempt<2: time.sleep(120)
    return rc


def watchdog_loop(interval=60):
    with JobLock(RUNS/".retrain_v2_watchdog.lock","retrain_v2_watchdog.py"):
        while True:
            findings=[]
            for hbpath in RUNS.glob("v2_R*/heartbeat.json"):
                heartbeat=read_json(hbpath)
                if heartbeat and alive(heartbeat["pid"]):
                    from datetime import datetime,timezone
                    age=(datetime.now(timezone.utc)-datetime.fromisoformat(heartbeat["timestamp"])).total_seconds()
                    if age>600: findings.append({"stall":str(hbpath),"age_s":age,"action":"log only; owner alive"})
            state=read_json(RUNS/"retrain_queue.json",{})
            if state and not alive(state.get("pid")) and any(j["status"]=="running" for j in state["jobs"]) and not (RUNS/"STOP_QUEUE").exists():
                # Restart only the dead coordinator. It waits for any live GPU owner.
                process=detached([str(PY),"-u",str(ROOT/"scripts/retrain_v2_queue.py")],RUNS/"retrain_queue.log",cwd=str(ROOT))
                findings.append({"restarted_dead_queue":process.pid})
            with (RUNS/"retrain_watchdog.jsonl").open("a",encoding="utf-8") as fh:
                fh.write(json.dumps({"timestamp":utcnow(),"findings":findings})+"\n")
            time.sleep(interval)
