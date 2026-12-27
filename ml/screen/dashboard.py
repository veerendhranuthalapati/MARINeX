"""Loopback-only status adapter for the registered formulation screen."""
from pathlib import Path
import ctypes as ct
import re,json,time,subprocess,datetime,collections,shutil
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[2]
runs=ROOT/'experiments/runs_new/screen_2026-12-25'
summary=ROOT/'reports/screen_2026-12-25/SCREEN_SUMMARY.md'
# Reuse the existing view without importing its job discovery or dataset helpers.
template=(ROOT/'scripts/real_s1_dashboard.py').read_text(encoding='utf8').split('PAGE = r"""',1)[1].split('async function tick()',1)[0]
page=template.replace('Supervisor / process','Screen · 40 hour budget').replace('training.log','TRAIN_LOG.md').replace('Best checkpoint','Best VAL AP').replace('GPU · last 60 min','GPU · last 60 min since monitor launch').replace('let PAUSE=88','let PAUSE=86')+r"""
async function tick(){
 const set=(id,value)=>$(id).textContent=value;
 try{
 const d=await (await fetch('/api/status',{cache:'no-store'})).json();
 if(!d.state)throw Error();
 set('exp','MARINeX · '+d.name+' · '+d.kind+' · REAL_S1 V1');
 set('pill',d.state); $('pill').style.background=COL[d.state]||'#667085';
 document.title=d.name+' · '+d.state+' · MARINeX Training Live';
 set('upd','GPU worker 36684 · '+new Date(d.now*1000).toLocaleTimeString()+' · '+d.phase+' progress last logged '+d.at+' · updates every 5 min');
 set('ep',d.epoch+' / '+d.total);set('st_lbl',d.phase=='TRAIN'?'TRAIN tiles':'VAL scenes');
 set('st',d.pos+' / '+d.size);$('stbar').style.width=100*d.pos/d.size+'%';
 set('temp',d.temp==null?'–':d.temp+' °C');$('temp').style.color=d.temp>=86?'var(--bad)':'';
 set('tempsub','Pause ≥86 · resume <80 · stop ≥95 °C');
 set('util',d.util==null?'–':d.util+'% · '+Math.round(d.power)+' W'); set('vram',d.mem||'');
 set('rate',d.speed?f(d.speed,1)+(d.phase=='TRAIN'?' tiles/min':' scenes/min'):'–');
 set('eta',d.speed?'Est. '+fmtS(60*(d.size-d.pos)/d.speed)+' from last sample':'Awaiting two progress samples');
 set('runp',d.hist.length+' / '+d.total+' epochs');$('runbar').style.width=100*d.hist.length/d.total+'%';
 set('bestep',d.best?'Epoch '+d.best.epoch+' · '+f(d.best.ap,5):'Pending');
 set('bestsub',d.best?'Scene AUROC '+f(d.best.auc,4)+' · pixel FPR '+f(d.best.fpr,4):'Awaiting VAL');
 set('hist_title','VAL · 386 scenes · look-alike FPR at 0.5');
 const table=$('hist');table.replaceChildren();
 function row(values){const r=table.insertRow();for(const x of values)r.insertCell().textContent=x}
 row(['Epoch','Train loss','Pixel AP','Scene AUROC','Pixel FPR','Scene FPR','All-scene AUROC','All-scene accuracy']);
 for(const r of d.hist)row([r.epoch,...['loss','ap','auc','fpr','scene_fpr','all_auc','all_accuracy'].map(k=>f(r[k],5))]);
 if(!d.hist.length)row(['No completed epochs']);
 set('log',d.log);$('log').scrollTop=$('log').scrollHeight;
 set('sup',d.status);
 const c=$('campaign');c.style.display='block';c.textContent=d.overview;
 chart(d.series,d.now);
 }catch(e){set('pill','UNAVAILABLE');set('upd','Cannot refresh screen data');}
}
tick();setInterval(tick,3000);
</script></body></html>"""
series=collections.deque(maxlen=1300)
stamp=lambda line:datetime.datetime.fromisoformat(line[2:21]).timestamp()
nv=ct.WinDLL('nvml.dll')
gpu=ct.c_void_p()
class Mem(ct.Structure):
    _fields_=[(s,ct.c_ulonglong) for s in ['total','free','used']]
class Util(ct.Structure):
    _fields_=[('core',ct.c_uint),('mem',ct.c_uint)]
kernel=ct.WinDLL('kernel32')
kernel.OpenProcess.restype=ct.c_void_p
worker=ct.c_void_p(kernel.OpenProcess(0x100000,False,36684))
def checked(code):
    if code:raise RuntimeError(code)
checked(nv.nvmlInit_v2())
checked(nv.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(gpu)))
def status():
    now=time.time()
    rows=summary.read_text(encoding='utf8').splitlines()
    ids=[p+str(i) for p,n in [('A',4),('B',8),('C',3)] for i in range(1,n+1)]
    entries={}
    for line in rows:
        fields=[v.strip() for v in line.split('|')]
        if len(fields)>10 and fields[1] in ids: entries[fields[1]]=fields
    name=list(entries)[-1]
    path=runs/name
    total={'A':12,'B':8,'C':50}[name[0]]
    log=(path/'TRAIN_LOG.md').read_text(encoding='utf8').splitlines()
    hist=[]
    for line in (path/'epochs.jsonl').read_text().splitlines():
        try:hist.append(json.loads(line))
        except ValueError:pass
    best=max((r for r in hist if 'ap' in r),key=lambda r:(r['ap'],r['auc'],-r['fpr']),default=None)
    epoch,phase=1,'TRAIN'
    pause=None
    paused=times=0
    points=[]
    for line in log[1:]:
        if len(line)<22:continue
        if ' pause ' in line:
            pause=stamp(line)
            times+=1
        elif ' resume ' in line and pause:
            paused+=stamp(line)-pause
            pause=None
        m=re.match(r'- \S+ epoch (\d+) (TRAIN,|loss |TRAIN |VAL )',line)
        if not m:continue
        e=int(m[1])
        stage='TRAIN' if 'TRAIN' in m[2] else 'VAL'
        if (e,stage)!=(epoch,phase):points=[]
        epoch,phase=e,stage
        n=re.search(r' (\d+)/(7192|386),',line)
        if n:points.append((stamp(line),int(n[1])))
    start=stamp(log[1])
    end=now if entries[name][10].startswith('started') else stamp(log[-1])
    if pause:paused+=end-pause
    size=7192 if phase=='TRAIN' else 386
    at,pos=points[-1] if points else (None,0)
    speed=None
    if len(points)>1:
        t,p=points[-min(4,len(points))]
        if at>t:speed=60*(pos-p)/(at-t)
    live=bool(worker and kernel.WaitForSingleObject(worker,0)==258)
    temp=util=power=mem=None
    try:
        a,b,c,m=ct.c_uint(),Util(),ct.c_uint(),Mem()
        checked(nv.nvmlDeviceGetTemperature(gpu,0,ct.byref(a)))
        checked(nv.nvmlDeviceGetUtilizationRates(gpu,ct.byref(b)))
        checked(nv.nvmlDeviceGetPowerUsage(gpu,ct.byref(c)))
        checked(nv.nvmlDeviceGetMemoryInfo(gpu,ct.byref(m)))
        temp,util,power=a.value,b.core,c.value/1000
        mem=f'VRAM {m.used//2**20} / {m.total//2**20} MiB'
    except RuntimeError:pass
    state='PAUSED_THERMAL' if pause else ('VALIDATING' if phase=='VAL' else 'TRAINING')
    if not live:state='IDLE' if temp is not None else 'UNAVAILABLE'
    if name=='C3' and entries[name][10]=='complete':state='COMPLETED'
    if any(l.startswith('Stopped ') for l in rows):state='STOPPED'
    if now-series[-1]['t']>=2 if series else True:
        series.append(dict(t=now,temp=temp,util=util,stage='thermal_pause' if state=='PAUSED_THERMAL' else 'validation' if state=='VALIDATING' else ''))
    elapsed=(now-stamp((runs/'A1/TRAIN_LOG.md').read_text().splitlines()[1]))/3600
    overview=f'{times:,} cooling pauses · {100*paused/max(1,end-start):.1f}% paused this run · {elapsed:.2f} / 40 hours elapsed · {shutil.disk_usage(ROOT).free/2**30:.2f} GiB free'
    items=[]
    for k in ids:
        r=entries.get(k)
        items.append(k+'  '+('pending' if not r else state if r[10].startswith('started') else r[10]+' · AP '+r[5]))
    return dict(name=name,kind={'A1':'U-Net','A2':'SegFormer','A3':'SupCon','A4':'Attention MIL'}[entries[name][2]],
        now=now,state=state,epoch=epoch,phase=phase,total=total,pos=pos,size=size,speed=speed,at=time.strftime('%H:%M:%S',time.localtime(at)) if at else 'pending',
        hist=hist,best=best,log='\n'.join(log[-25:]),status='\n'.join(items),overview=overview,
        temp=temp,util=util,power=power,mem=mem,series=[x for x in series if x['t']>now-3600])
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get('Host') not in ('localhost:8765','127.0.0.1:8765'):return self.send_error(403)
        if self.path=='/':body,typ=page.encode(),'text/html'
        elif self.path=='/api/status':
            try:body,typ=json.dumps(status(),allow_nan=False).encode(),'application/json'
            except Exception:return self.send_error(503)
        else:return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(body)
    def log_message(self,*args):pass
if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()

