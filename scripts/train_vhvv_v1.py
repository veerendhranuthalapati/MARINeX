"""Windows, original checkout only. Run smoke, then full, or resume."""
import ast, csv, ctypes as ct, json, os, random, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(r'C:\Users\veere\Desktop\MARINeX')
def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()
if Path.cwd() != ROOT or Path(git('rev-parse','--show-toplevel')).resolve() != ROOT:
    raise RuntimeError('wrong root')
sys.path.insert(0, str(ROOT))
from ml.models.unet import UNetBaseline

# Only the standalone NumPy functions are needed. sklearn is absent offline.
tree = ast.parse(Path('ml/evaluation/metrics.py').read_text(encoding='utf-8-sig'))
names = {'threshold_confusion_counts','precision_recall_from_count_table','average_precision_from_counts'}
tree.body = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
assert len(tree.body)==3
exec(compile(tree,'ml/evaluation/metrics.py','exec'))

config = Path('configs/training/real_s1_v1_baseline_vhvv_v1.yaml').read_text()
c = yaml.safe_load(config)
assert c['channels']==['VH','VV'] and not c['swap'] and c['splits']==['TRAIN','VAL']
assert c['tile']==c['stride']==256 and c['threshold']==.5
assert c['guard']==dict(pause_c=86,resume_below_c=80,stop_c=90,min_free_gib=5)
mode, = sys.argv[1:]
assert mode in ('smoke','full','resume')
smoke = mode=='smoke'
report = Path(c['reports'])
out = Path(c['output'])
data = Path(os.getenv('MARINEX_DATA_ROOT') or Path.home()/'marinex_data')
seed = c['seed']
batch = c['batch_size']
commit = git('rev-parse','HEAD')
stamp = lambda: datetime.now().isoformat(timespec='seconds')
def create(path, text):
    with path.open('x',encoding='utf8') as f:
        f.write(text)
def append(path,text):
    with path.open('a',encoding='utf8') as f:
        f.write(text+'\n')

def rows():
    groups = {'TRAIN':[], 'VAL':[]}
    seen=set()
    with (data/c['index']).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            split=r['dataset_split']
            if split not in groups:
                continue
            key=r['sample_id']
            if (r['source_record'] not in ('8346860','8253899') or r['status']!='verified'
                or key in seen or Path(key).name!=key or any(v in key.lower() for v in
                 ('test','locked','partiii','13761290','final'))):
                raise ValueError('unsafe or inconsistent row')
            seen.add(key)
            path=data/c['cache']/(key+'.npz')
            if not path.is_file() or not path.resolve().is_relative_to((data/c['cache']).resolve()):
                raise ValueError('invalid cache location')
            groups[split].append((path,r['class']))
    assert [len(g) for g in groups.values()]==[1798,386]
    return groups

nv=ct.WinDLL('nvml.dll')
handle=ct.c_void_p()
def check(code):
    if code: raise RuntimeError(f'NVML error {code}')
check(nv.nvmlInit_v2())
check(nv.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(handle)))
def temp():
    t=ct.c_uint()
    check(nv.nvmlDeviceGetTemperature(handle,0,ct.byref(t)))
    return t.value
def free():
    return shutil.disk_usage(ROOT).free/2**30
def alone():
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
    if any(s.strip() and s.strip()!=str(os.getpid()) for s in pids.splitlines()):
        raise RuntimeError('another GPU compute process')
def log(msg):
    s=stamp()+' '+msg
    print(s,flush=True)
    if not smoke: append(report/'TRAIN_LOG.md','- '+s)

peak=0
pauses=0
steps=0
first_loss=None
observations=[]
last_log=last_check=0
phase='startup'
def guard(force=False, reserve=0):
    global peak,pauses,last_log,last_check
    paused=False
    while True:
        now=time.monotonic()
        t=temp()
        peak=max(peak,t)
        disk=free()
        if t>=90: raise RuntimeError(f'hard stop at {t} C')
        if disk<=5+reserve: raise RuntimeError(f'disk guard {disk:.3f} GiB')
        if now-last_check>=60 or not last_check:
            alone()
            last_check=now
        if force or not last_log or now-last_log>=600:
            if smoke: observations.append(dict(step=steps,phase=phase,celsius=t,free_gib=disk))
            log(f'{phase} step {steps}, {t} C, free {disk:.3f} GiB')
            force=False
            last_log=now
        if not paused and t<86: return
        if paused and t<80:
            log(f'resumed at {t} C')
            return
        if not paused:
            pauses+=1
            log(f'paused at {t} C')
            paused=True
        time.sleep(1)

def batches(pool,train,epoch):
    rng=random.Random(seed+epoch if train else seed)
    scenes=list(pool)
    if smoke:
        # Four fixed tiles per scene, class coverage without searching masks.
        scenes=[s for cls in ('oil','no_oil','lookalike') for s in
                rng.sample([p for p in pool if p[1]==cls],(2 if cls=='oil' else 1)*(2 if train else 1))]
    if train: rng.shuffle(scenes)
    for start in range(0,len(scenes),4):
        tiles=[]
        for path,_ in scenes[start:start+4]:
            guard()
            with np.load(path,allow_pickle=False) as z:
                x=z['img'].astype(np.float32,copy=False)
                y=z['mask'].astype(np.float32,copy=False)
            if x.shape!=(2048,2048,2) or y.shape!=(2048,2048) or not np.isfinite(x).all() or y.min()<0 or y.max()>1:
                raise ValueError('invalid cache array')
            np.clip(x,*c['clip_db'],out=x)
            for k in (rng.sample(range(64),4) if smoke else range(64)):
                r,s=divmod(k,8)
                a=np.s_[r*256:r*256+256,s*256:s*256+256]
                tiles.append((x[a],y[a]))
        if train: rng.shuffle(tiles)
        for j in range(0,len(tiles),batch):
            xx,yy=zip(*tiles[j:j+batch])
            yield torch.from_numpy(np.stack(xx)).permute(0,3,1,2),torch.from_numpy(np.stack(yy))[:,None]

def epoch_pass(pool,epoch,train):
    global phase,steps,first_loss
    model.train(train)
    phase=f'epoch {epoch} '+('TRAIN' if train else 'VAL')
    total=n=0
    counts=np.zeros((len(th),4),dtype=np.int64)
    with torch.set_grad_enabled(train):
        for x,y in batches(pool,train,epoch):
            guard()
            assert x.dtype==y.dtype==torch.float32 and not x.is_cuda and not y.is_cuda
            x=x.cuda()
            y=y.cuda()
            if train: opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=not train):
                raw=model(x)
            logits=raw.float()
            p=logits.sigmoid()
            dice=(2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)
            loss=criterion(logits,y)+(1-dice).mean()
            value=loss.item()
            if not np.isfinite(value): raise FloatingPointError('nonfinite loss')
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                opt.step()
                if steps==0:
                    torch.cuda.synchronize()
                    assert opt.state[next(model.parameters())]['step'].item()==1
                    first_loss=value
                    log(f'First forward and AdamW step complete, loss {value:.8f}')
            else:
                assert raw.dtype==torch.float16
                scores=lookup[raw.cpu().numpy().view(np.uint16)]
                if not np.isfinite(scores).all(): raise FloatingPointError('nonfinite score')
                counts+=threshold_confusion_counts(y.cpu().numpy(),scores,th)
            total+=value*len(y)
            n+=len(y)
            steps+=1
            guard(smoke and (steps%10==0 or steps<=6))
    assert n==((32 if train else 16) if smoke else len(pool)*64)
    guard(True)
    if train: return total/n
    precision,recall=precision_recall_from_count_table(counts)
    idx=np.searchsorted(th,.5)
    assert th[idx]==.5
    return total/n,float(precision[idx]),float(recall[idx]),float(average_precision_from_counts(counts)),int(counts[idx,0]+counts[idx,2])

fields=['epoch','train_loss','val_loss','precision','recall','ap','val_positive_pixels','peak_c','peak_vram_mib','pauses','steps']
metrics=report/'train_metrics.csv'
full=out/'full'
smokefile=report/'smoke_result_v2.json'
smokemd=report/'SMOKE_REPORT_v2.md'
summaryfile=report/'TRAIN_REPORT_v2.md'
def summary(status):
    with metrics.open() as f: history=list(csv.DictReader(f))
    best=max(history,key=lambda r:float(r['ap'])) if history else None
    text='# REAL_S1 V1 | '+status+'\n\n'+(report/'CHANNEL_CHECK.md').read_text()
    text+='\n## Configuration\n\n```yaml\n'+config+'```\n'
    text+='\n## Smoke\n'+smokemd.read_text()
    text+='\n## Full baseline\nBest VAL row: '+str(best)+'\n\n'
    text+='Peak GPU temperature '+str(peak)+' C, peak allocated VRAM '+str(vram())+' MiB, pauses '+str(pauses)+'.\n'
    text+='\nNo label changes, channel swap, augmentation, threshold search or split changes. TEST was not touched. VAL-only results at 0.5. No threshold was chosen on TEST.\n'
    text+='\nEpoch folders are immutable. Use the newest completed last.pt for resume and newest best.pt for selection. AP uses all distinct float32 sigmoid scores from finite FP16 validation logits.\n'
    text+='\n## Events\n'+(report/'TRAIN_LOG.md').read_text()+'\n## Full metrics curve\n\n```csv\n'+metrics.read_text()+'```\n'
    create(summaryfile,text)

prior_mem=0
def vram():
    return max(prior_mem,round(torch.cuda.max_memory_allocated()/2**20,2))
def run():
    global model,opt,criterion,lookup,th,steps,pauses,peak,prior_mem
    guard(True)
    pools=rows()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    model=UNetBaseline(in_channels=c['model']['in_channels'],base_features=c['model']['base_features']).to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=c['epochs'])
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([c['pos_weight']],device='cuda'))
    vals=np.arange(65536,dtype=np.uint16).view(np.float16)
    lookup=torch.from_numpy(vals).cuda().float().sigmoid().cpu().numpy()
    lookup[~np.isfinite(vals)]=np.nan
    th=np.unique(lookup[np.isfinite(lookup)])
    best=-1
    start=1
    if mode=='resume':
        with metrics.open() as f: hist=list(csv.DictReader(f))
        if hist:
            start=int(hist[-1]['epoch'])+1
            state=torch.load(full/f'epoch_{start-1:03}'/'last.pt',map_location='cpu',weights_only=True)
            assert state['config']==config and state['epoch']==start-1 and state['commit']==commit
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            sched.load_state_dict(state['scheduler'])
            best=state['best_ap']
            steps=state['steps']
            pauses=state['pauses']
            peak=max(peak,state['peak_c'])
            prior_mem=state['peak_vram_mib']
            torch.set_rng_state(state['cpu_rng'])
            torch.cuda.set_rng_state(state['gpu_rng'])
            del state
            log(f'Resuming epoch {start}')
    for e in range(start,2 if smoke else c['epochs']+1):
        folder=out/'smoke_v2' if smoke else full/f'epoch_{e:03}'
        if folder.exists(): raise FileExistsError(folder)
        guard(True,.13)
        train_loss=epoch_pass(pools['TRAIN'],e,True)
        vl,pr,rc,ap,pos=epoch_pass(pools['VAL'],e,False)
        sched.step()
        if not np.isfinite([train_loss,vl,pr,rc,ap]).all(): raise FloatingPointError('nonfinite metric')
        guard(True,.13)
        row=dict(zip(fields,[e,train_loss,vl,pr,rc,ap,pos,peak,vram(),pauses,steps]))
        improved=ap>best
        best=max(best,ap)
        folder.mkdir()
        ck=folder/'last.pt'
        with ck.open('xb') as f:
            torch.save(dict(**row,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                       cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),best_ap=best,
                       config=config,commit=commit),f)
        if smoke:
            saved=torch.load(ck,map_location='cpu',weights_only=True)
            assert saved['epoch']==1 and len(saved['optimizer']['state']) and saved['steps']==6
            assert all(torch.isfinite(z).all() for z in saved['model'].values())
            record=dict(**row,train_tiles=32,val_tiles=16,threshold=.5,commit=commit,device=torch.cuda.get_device_name(),status='passed',config=config)
            guard(True)
            assert first_loss is not None and np.isfinite(first_loss)
            record.update(first_loss=first_loss,first_optimizer_step=True,checkpoint=str(ck),
                          peak_c=peak,peak_vram_mib=vram(),free_gib=free(),pauses=pauses,
                          observations=observations)
            if peak>=86 or record['free_gib']<=5 or not ck.is_file():
                raise RuntimeError('Smoke gate failed')
            create(smokemd,f"""# REAL_S1 V1 smoke v2 | Passed
First forward and synchronized AdamW step completed with finite loss {first_loss:.8f}.
Fresh seed 42. 32 TRAIN tiles, 16 VAL tiles, batch 8. Four random tiles per scene from a fixed class-stratified subset. VAL positive pixels {pos}.
TRAIN loss {train_loss:.6f}, VAL loss {vl:.6f}, VAL precision {pr:.6f}, recall {rc:.6f} at 0.5. VAL AP {ap:.6f}.
Peak {peak} C, {vram()} MiB allocated, {pauses} pauses. Six batches logged individually, {record['free_gib']:.3f} GiB free after checkpoint.
Checkpoint {ck} reloaded on CPU. No nonfinite model tensors. Smoke only, no selection or threshold tuning. TEST untouched.
""")
            create(smokefile,json.dumps(record,indent=2,allow_nan=False))
        else:
            if improved: os.link(ck,folder/'best.pt')
            append(metrics,','.join(str(row[k]) for k in fields))
        log(str(row))
    if not smoke: summary('Completed 50 epochs')

if smoke:
    for path in (out/'smoke_v2',smokefile,smokemd):
        if path.exists(): raise FileExistsError(path)
else:
    record=json.loads(smokefile.read_text())
    assert record['status']=='passed' and record['config']==config and record['commit']==commit
    assert record['peak_c']<86 and record['free_gib']>5 and Path(record['checkpoint']).is_file()
    assert np.isfinite(record['train_loss']) and record['first_optimizer_step']
    if summaryfile.exists(): raise FileExistsError('report already exists')
    if mode=='full':
        for path in (full,metrics,report/'TRAIN_LOG.md'):
            if path.exists(): raise FileExistsError(path)
        full.mkdir()
        create(metrics,','.join(fields)+'\n')
        create(report/'TRAIN_LOG.md','# VAL-only baseline | '+commit+'\n')
# A single nonblocking Windows file lock also protects launch/resume races.
import msvcrt
with (out/'runner_v2.lock').open('a+b') as lock:
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        run()
    except Exception as err:
        log('STOP '+repr(err))
        if not smoke:
            summary('Stopped: '+repr(err))
        else:
            if not smokemd.exists():
                create(smokemd,f'# Smoke v2 stopped\n{err!r}\nSteps {steps}, peak {peak} C, {vram()} MiB allocated.\n')
            if not smokefile.exists():
                create(smokefile,json.dumps(dict(status='failed',error=repr(err),steps=steps,
                       first_loss=first_loss,peak_c=peak,peak_vram_mib=vram(),observations=observations),indent=2))
        raise

