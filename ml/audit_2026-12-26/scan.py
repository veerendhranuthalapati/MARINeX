import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import csv,io,zipfile,time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
out=Path('reports/data_audit_2026-12-26')
root=Path(os.environ.get('MARINEX_DATA_ROOT') or Path.home()/'marinex_data')/'processed/sentinel1'
def rows():
 with (root/'cache_index.csv').open(encoding='utf-8-sig') as f:
  for r in csv.DictReader(f):
   if r['dataset_split'] not in ('TRAIN','VAL'):continue
   key=r['sample_id']
   assert r['source_record'] in ('8253899','8346860') and r['status']=='verified'
   assert Path(key).name==key and not any(i in key.lower() for i in ['test','locked','partiii','13761290','final'])
   yield r
def stats(bins):
 v,c=bins
 cum=c.cumsum()
 n=cum[-1]
 mean=(v*c).sum()/n
 std=np.sqrt((((v-mean)**2)*c).sum()/n)
 def quant(p):
  j=(n-1)*p
  lo=int(j)
  return v[cum.searchsorted(lo+1)]*(1-j+lo)+v[cum.searchsorted(min(n,lo+2))]*(j-lo)
 return [mean,quant(.5),std,quant(.05),quant(.95)]
def hist(x):
 if x.dtype==np.float16:
  h=np.bincount(x.view(np.uint16))
  ix=h.nonzero()[0]
  v=ix.astype('uint16').view('float16').astype(float)
  order=np.argsort(v)
  return v[order],h[ix[order]]
 v,n=np.unique(x,return_counts=True)
 return v.astype(float),n
def scan(r):
 path=root/'cache'/(r['sample_id']+'.npz')
 assert path.resolve().is_relative_to((root/'cache').resolve())
 with zipfile.ZipFile(path) as z:
  x,y=[np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False) for k in ['img','mask']]
 assert x.shape==(2048,2048,2) and y.shape==(2048,2048) and y.max()<=1 and y.sum()==int(r['positive_pixels'])
 def tiles(v):return v.reshape(8,256,8,256).transpose(0,2,1,3).reshape(64,-1)
 a,b=[tiles(x[:,:,i]) for i in (0,1)]
 if x.dtype==np.float16:
  u=a.view('uint16')&32767
  v=b.view('uint16')&32767
  nan=(u>31744)|(v>31744)
  inf=(u==31744)|(v==31744)
  zero=(u|v)==0
 else:
  nan=np.isnan(a)|np.isnan(b)
  inf=np.isinf(a)|np.isinf(b)
  zero=(a==0)&(b==0)
 bad=nan|inf|zero
 table=np.zeros((65,15),dtype=float)
 table[1:,:5]=np.stack([m.sum(1) for m in (nan,inf,zero,bad,tiles(y))],axis=1)
 table[0,:5]=table[1:,:5].sum(0)
 table[:,5:]=np.nan
 bins=[]
 for i,channel in enumerate((a,b)):
  sl=slice(5+5*i,10+5*i)
  for j,t in enumerate(channel):
   if table[j+1,3]: t=t[~bad[j]]
   if t.size:table[j+1,sl]=stats(hist(t))
  h=hist(channel[~bad] if table[0,3] else channel.ravel())
  if h[0].size:table[0,sl]=stats(h)
  bins.extend(h)
 return table,bins,str(x.dtype)
if __name__=='__main__':
 out.mkdir()
 rs=list(rows())
 start=time.time()
 # Bound in-flight scenes and retain only sparse TRAIN histograms.
 tables=[];dtypes=[]
 with ThreadPoolExecutor(2) as pool,(out/'train_hist.bin').open('xb') as stream:
  for k in range(0,len(rs),6):
   for r,(t,h,dt) in zip(rs[k:k+6],pool.map(scan,rs[k:k+6])):
    tables.append(t);dtypes.append(dt)
    if r['dataset_split']=='TRAIN':
     for arr in h:np.save(stream,arr,allow_pickle=False)
   if k%120==0:print(len(tables),round(time.time()-start,2),flush=True)
 with (out/'features.npz').open('xb') as f:np.savez(f,data=tables,ids=[r['sample_id'] for r in rs],dtype=dtypes)
 print('complete',len(tables),time.time()-start)

