"""Serial, append-only formulation screen. Launch once from original checkout."""
import csv, ctypes as ct, hashlib, json, math, os, random, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT=Path(r'C:\Users\veere\Desktop\MARINeX')
def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()
if Path.cwd()!=ROOT or Path(git('rev-parse','--show-toplevel')).resolve()!=ROOT:
    raise RuntimeError('unexpected root')
sys.path.insert(0,str(ROOT))
from ml.screen.formulations import Candidate
from ml.screen.val_metrics import Val

report=Path('reports/screen_2026-12-25')
store=Path('experiments/runs_new/screen_2026-12-25')
summary=report/'SCREEN_SUMMARY.md'
ready=report/'SELECTION_READY.md'
base=Path(os.getenv('MARINEX_DATA_ROOT') or Path.home()/'marinex_data')
reg=(report/'PRE_REGISTRATION.md').read_text()
configs={}
for phase,count in [('A',4),('B',8),('C',3)]:
    for i in range(1,count+1):
        name=f'{phase}{i}'
        txt=Path(f'configs/screen/{name}.yaml').read_text()
        assert f'### configs/screen/{name}.yaml\n\n```yaml\n'+txt+'```' in reg
        configs[name]=yaml.safe_load(txt)
commit=git('rev-parse','HEAD')
clock=time.monotonic
stamp=lambda:datetime.now().isoformat(timespec='seconds')
def new(p,s):
    with p.open('x',encoding='utf8') as f:f.write(s)
def add(p,s):
    with p.open('a',encoding='utf8') as f:f.write(s+'\n')
def log(s):
    add(folder/'TRAIN_LOG.md',f'- {stamp()} {s}')

class Stop(RuntimeError): pass
def records():
    groups={'TRAIN':[],'VAL':[]}
    seen=set()
    pos=0
    cache=(base/configs['A1']['cache']).resolve()
    with (base/configs['A1']['index']).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            split=r['dataset_split']
            if split not in groups: continue
            key=r['sample_id']
            if (key in seen or r['source_record'] not in ('8253899','8346860') or
                r['status']!='verified' or Path(key).name!=key or
                any(s in key.lower() for s in ('test','locked','partiii','13761290','final'))):
                raise Stop('invalid row')
            seen.add(key)
            path=cache/(key+'.npz')
            if not path.resolve().is_relative_to(cache) or not path.is_file():
                raise Stop('invalid path')
            cls=('oil','lookalike','no_oil').index(r['class'])
            groups[split].append((path,cls))
            if split=='TRAIN': pos+=int(r['positive_pixels'])
    assert len(groups['TRAIN'])==1798 and len(groups['VAL'])==386 and pos==106346745
    return groups['TRAIN'],groups['VAL'],(1798*2048**2-pos)/pos

def read(path,mask=True):
    with np.load(path,allow_pickle=False) as z:
        x=z['img'].astype(np.float32,copy=False)
        y=z['mask'] if mask and 'mask' in z else None
    assert x.shape==(2048,2048,2)
    if not np.isfinite(x).all(): raise FloatingPointError('nonfinite image')
    if y is not None: assert y.shape==(2048,2048) and y.min()>=0 and y.max()<=1
    np.clip(x,-50,10,out=x)
    return x,y

def crops(c,e):
    rng=random.Random(c['seed']+e)
    order=list(train)
    rng.shuffle(order)
    mil=c['kind']=='A4'
    xs,ys,labels=[],[],[]
    for index,(path,cls) in enumerate(order):
        guard()
        x,y=read(path,not mil)
        if not mil: assert y is not None
        positives=np.flatnonzero(y) if y is not None and cls==0 else []
        for j in range(4):
            gen=random.Random(100000*e+index*4+j)
            a,b=gen.randrange(1793),gen.randrange(1793)
            if len(positives) and gen.random()<c['positive_fraction']:
                u,v=divmod(int(gen.choice(positives)),2048)
                a,b=[max(0,min(1792,z-128)) for z in (u,v)]
            region=np.s_[a:a+256,b:b+256]
            k=gen.randrange(4)
            flip=gen.random()<.5
            def aug(t):
                if c['augmentation']=='off': return t.copy()
                return np.rot90(t[::-1] if flip else t,k).copy()
            xs.append(aug(x[region]))
            if y is not None: ys.append(aug(y[region]))
            labels.append(cls)
        if len(xs)==c['batch_size'] or index+1==len(order):
            yield (torch.from_numpy(np.stack(xs)).permute(0,3,1,2),
                   torch.from_numpy(np.stack(ys).astype('float32'))[:,None] if ys else None,
                   torch.tensor(labels))
            xs,ys,labels=[],[],[]

nv=ct.WinDLL('nvml.dll')
handle=ct.c_void_p()
def checked(code):
    if code: raise Stop(f'NVML {code}')
def alone():
    for pid in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines():
        if pid.strip() and pid.strip()!=str(os.getpid()): raise Stop('GPU busy')
def guard(reserve=0):
    global peak,pauses,last_check,last_log
    paused=False
    while True:
        t=ct.c_uint()
        checked(nv.nvmlDeviceGetTemperature(handle,0,ct.byref(t)))
        t=t.value
        peak=max(peak,t)
        if t>=95: raise Stop(f'hard stop {t} C')
        if clock()-started>=40*3600: raise Stop('40 GPU hours budget')
        free=shutil.disk_usage(ROOT).free/2**30
        if free<=5+reserve: raise Stop(f'disk guard {free:.3f} GiB')
        if clock()-last_check>=60:
            alone()
            last_check=clock()
        if clock()-last_log>=300:
            log(f'{progress}, {t} C, {free:.3f} GiB free, {pauses} pauses')
            last_log=clock()
        if not paused and t<86: return
        if paused and t<80:
            log(f'resume {t} C')
            return
        if not paused:
            pauses+=1
            log(f'pause {t} C')
            paused=True
        time.sleep(1)

@torch.inference_mode()
def evaluate(model,c,e):
    global progress
    model.eval()
    metrics=Val()
    for i,(path,cls) in enumerate(val):
        progress=f'epoch {e} VAL {i+1}/{len(val)}'
        guard()
        x,y=read(path)
        x=x.reshape(8,256,8,256,2).transpose(0,2,1,3,4).reshape(64,256,256,2)
        x=torch.from_numpy(x).permute(0,3,1,2)
        maps,vecs=[],[]
        for chunk in x.split(c['batch_size']):
            guard()
            p,f=model.scores(chunk.cuda())
            maps.append(p.cpu().numpy())
            if f is not None: vecs.append(f)
        p=np.concatenate(maps).reshape(8,8,256,256).transpose(0,2,1,3).reshape(2048,2048)
        score=model.bag(torch.cat(vecs),64).softmax(1)[0,0].item() if vecs else p.mean(dtype='float64')
        metrics.add(cls,p,y,score)
    result=metrics.result()
    if not all(math.isfinite(x) for x in result.values()): raise FloatingPointError('nonfinite metrics')
    assert result['scenes']==386 and result['pixels']>0
    return result

def rank(m):
    return (-m['ap'],-m['auc'],m['fpr'])
def fit(c):
    global progress
    guard(.12)
    available,total=torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    log(f'Preflight free VRAM {available/2**20:.0f}/{total/2**20:.0f} MiB, batch {c["batch_size"]}, pos_weight {ratio if c["kind"]!="A4" else "unused"}')
    if available<2**29: raise torch.cuda.OutOfMemoryError('insufficient free VRAM')
    torch.manual_seed(c['seed'])
    np.random.seed(c['seed'])
    random.seed(c['seed'])
    model=Candidate(c)
    h=hashlib.sha256()
    for p in model.state_dict().values(): h.update(p.numpy().tobytes())
    log('Fresh initialization SHA256 '+h.hexdigest())
    model=model.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=c['epochs'])
    pw=torch.tensor([ratio],device='cuda')
    state=None
    for e in range(1,c['epochs']+1):
        model.train()
        pre=e<=c.get('pretrain_epochs',0)
        if c['kind']=='A3' and not pre: model.head_stage()
        running=0
        n=0
        progress=f'epoch {e} TRAIN'
        log(f'{progress}, pretrain={pre}, lr={opt.param_groups[0]["lr"]}')
        for x,y,classes in crops(c,e):
            progress=f'epoch {e} TRAIN {n}/7192'
            guard()
            opt.zero_grad(set_to_none=True)
            loss=model.objective(x.cuda(),y.cuda() if y is not None else None,classes.cuda(),pre,pw)
            v=loss.item()
            if not math.isfinite(v): raise FloatingPointError('nonfinite loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'] or math.inf)
            if not torch.isfinite(norm).item(): raise FloatingPointError('nonfinite gradients')
            opt.step()
            torch.cuda.synchronize()
            n+=len(x)
            running+=v*len(x)
            if n==len(x): log(f'first update loss {v:.8f}')
            guard()
        assert n==7192
        scheduler.step()
        log(f'epoch {e} loss {running/n:.8f}, peak {peak} C, VRAM {torch.cuda.max_memory_allocated()/2**20:.1f} MiB')
        row=dict(epoch=e,loss=running/n)
        if not pre:
            row.update(evaluate(model,c,e))
            old=current['best']
            if old and row['ap']==old['ap']:
                log(f'AP tie epochs {old["epoch"]} and {e}')
                ties.append(f'{current["id"]} epochs {old["epoch"]} and {e}')
            if not old or rank(row)<rank(old):
                guard(.12)
                state={k:v.detach().cpu() for k,v in model.state_dict().items()}
                current['best']=row
            log('VAL '+json.dumps(row))
        current['epochs']=e
        add(folder/'epochs.jsonl',json.dumps(row))
        guard()
    guard(.12)
    with (folder/'best.pt').open('xb') as f:
        torch.save(dict(config=c,commit=commit,metrics=current['best'],model=state),f)
    log(f'best.pt saved from epoch {current["best"]["epoch"]}')

def describe(m):
    if not m: return 'NA | NA | NA | NA'
    return f'{m["ap"]:.8f} | {m["auc"]:.8f} | {m["fpr"]:.8f} | {m["ap"]-.1067:+.8f}'
def run(name,c,change):
    global current,folder,peak,pauses,last_log,progress
    folder=store/name
    folder.mkdir()
    new(folder/'config.yaml',yaml.safe_dump(c))
    new(folder/'TRAIN_LOG.md',f'# {name} {c["kind"]} | {change} | {commit}\n')
    new(folder/'epochs.jsonl','')
    peak=pauses=0
    last_log=-300
    progress='startup'
    begin=clock()
    current=dict(id=name,kind=c['kind'],change=change,epochs=0,best=None,config=c,status='interrupted')
    add(summary,f'| {name} | {c["kind"]} | {change} | 0 | - | - | - | - | 0 | started {stamp()} |')
    try:
        fit(c)
        current['status']='complete'
    except (FloatingPointError,torch.cuda.OutOfMemoryError) as err:
        current['status']=type(err).__name__
        log(str(err))
    except Exception as err:
        current['status']='stopped '+str(err).replace('\n',' ')[:180]
        raise
    finally:
        hours=(clock()-begin)/3600
        current.update(hours=hours,peak_c=peak,pauses=pauses)
        log(f'{current["status"]}, hours {hours:.5f}, peak {peak} C, pauses {pauses}')
        new(folder/'result.json',json.dumps(current,indent=2))
        results.append(current)
        add(summary,f'| {name} | {c["kind"]} | {change} | {current["epochs"]} | {describe(current["best"])} | {hours:.5f} | {current["status"]} |')
    torch.cuda.empty_cache()
    return current

def ordered(prefix):
    pool=[r for r in results if r['status']=='complete' and r['id'][0] in prefix]
    pool.sort(key=lambda r:(rank(r['best']),r['id']))
    for a,b in zip(pool,pool[1:]):
        if a['best']['ap']==b['best']['ap']: ties.append(a['id']+' and '+b['id'])
    return pool

def screen():
    for name in ['A1','A2','A3','A4']:
        run(name,dict(configs[name],kind=name),'formulation')
    a=ordered('A')
    if not a: raise Stop('no completed A run')
    winner=a[0]
    for i in range(1,9):
        name=f'B{i}'
        spec=configs[name]
        c=dict(winner['config'],epochs=spec['epochs'])
        c.update(spec['change'])
        if c['kind']=='A3': c.update(pretrain_epochs=4,head_epochs=4)
        run(name,c,winner['id']+' '+(str(spec['change']) if spec['change'] else 'control'))
    unique=[]
    seen=set()
    for r in ordered('AB'):
        key=tuple(r['config'][k] for k in ('kind','batch_size','lr','grad_clip','weight_decay','augmentation'))
        if key not in seen:
            seen.add(key)
            unique.append(r)
    if len(unique)<3: raise Stop('insufficient distinct candidates')
    for i,r in enumerate(unique[:3],1):
        name=f'C{i}'
        c=dict(r['config'],epochs=configs[name]['epochs'])
        if c['kind']=='A3': c.update(pretrain_epochs=25,head_epochs=25)
        run(name,c,'from '+r['id'])
    ranked=ordered('C')
    if len(ranked)<3: raise Stop('incomplete Phase C')
    text='# Selection ready | VAL only\n\n| Run | Source | Epoch | Pixel AP | Scene AUROC | Look-alike FPR | AP minus B0 grid |\n|---|---|---:|---:|---:|---:|---:|\n'
    for r in ranked:
        text+=f'| {r["id"]} | {r["change"]} | {r["best"]["epoch"]} | {describe(r["best"])} |\n'
    new(ready,text+'\nAP ties: '+str(ties)+'\nNo held-out evaluation. See PRE_REGISTRATION.md for limits on B0 comparison.\n')

if __name__=='__main__':
    if any(p.exists() for p in (summary,ready,store)): raise FileExistsError('existing screen')
    train,val,ratio=records()
    checked(nv.nvmlInit_v2())
    checked(nv.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(handle)))
    alone()
    if shutil.disk_usage(ROOT).free<5.2*2**30: raise Stop('free space')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    store.mkdir(parents=True)
    new(summary,'# Screen | VAL only\n\nAppend-only events. Started rows are superseded by completion or failure rows. AP minus B0 VAL AP_grid 0.1067 is descriptive only. B0 look-alike FPR 0.222774 was at 0.95, screen FPR at 0.5. B0 scene AUROC unavailable.\n\n| ID | Formulation | Factor | Epochs | Best AP | Scene AUROC | Look-alike FPR | AP minus B0 grid | GPU h | Status |\n|---|---|---|---:|---:|---:|---:|---:|---:|---|\n')
    results=[]
    ties=[]
    last_check=started=clock()
    try:
        screen()
    except Exception as exc:
        add(summary,'\nStopped '+stamp()+' '+repr(exc))
        raise
    finally:
        add(summary,f'\nElapsed GPU budget hours {(clock()-started)/3600:.5f}. AP ties {ties}. No TEST evaluation.')

