from scan import *
import json,itertools,collections
splits=['TRAIN','VAL']
classes=['oil','lookalike','no_oil']
def dist(x):
 return [float(i) for i in np.percentile(x,[0,25,50,75,95,100])]
def logistic(x,y,z):
 # Minimize summed negative log likelihood with L2 = 1 and unpenalized intercept.
 mean=x.mean(0); std=x.std(0); std[std==0]=1
 def design(q):return np.column_stack((np.ones(len(q)),(q-mean)/std))
 x=design(x);z=design(z)
 w=np.zeros(x.shape[1]);reg=np.eye(len(w));reg[0,0]=0
 def objective(w):
  a=x@w
  return (np.logaddexp(0,a)-y*a).sum()+.5*w@reg@w
 for it in range(100):
  p=1/(1+np.exp(-np.clip(x@w,-700,700)))
  grad=x.T@(p-y)+reg@w
  if np.max(abs(grad))/len(y)<1e-9:break
  step=np.linalg.solve(x.T@(x*(p*(1-p))[:,None])+reg,grad)
  scale=1
  while objective(w-scale*step)>objective(w)+1e-9:
   scale/=2
   if scale<1e-10:raise ValueError('Newton step')
  w-=scale*step
 else:raise ValueError('unconverged')
 return z@w,it
def auc(y,s):
 neg=np.sort(s[~y]);pos=s[y]
 wins=neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')
 return float(wins.mean()/(2*len(neg)))
def norms(rs,t):
 tr=np.array([r['dataset_split']=='TRAIN' for r in rs])
 refs=np.nanmedian(t[tr,0,6::5],0)
 summary=[]
 with (out/'train_hist.bin').open('rb') as f:
  hist=[[tuple(np.load(f,allow_pickle=False) for _ in range(2)) for j in range(2)] for i in range(tr.sum())]
  assert not f.read(1)
 for j,channel in enumerate(['VH','VV']):
  values=collections.Counter()
  for h in hist:
   v,n=h[j]
   values.update(dict(zip(v.tolist(),n.tolist())))
  vv=np.array(sorted(values));nn=np.array([values[v] for v in vv])
  def pct(v,n):
   c=n.cumsum();idx=(c[-1]-1)*np.array([.02,.98])
   a=idx.astype('int64');b=np.minimum(a+1,c[-1]-1)
   return v[c.searchsorted(a+1)]*(1-(idx-a))+v[c.searchsorted(b+1)]*(idx-a)
  pooled=pct(vv,nn)
  for scheme in ['scene P2-P98','pooled P2-P98','raw clip','scene median + clip']:
   lo=hi=total=0;low=np.inf;high=-np.inf
   for i,bins in enumerate(hist):
    v,n=bins[j]
    if not len(v):continue
    if scheme=='scene median + clip':
     v=v.astype('float32')-np.float32(t[tr,0,6+j*5][i])+np.float32(refs[j])
    a,b=pct(v,n) if scheme=='scene P2-P98' else pooled if scheme=='pooled P2-P98' else (-50.,10.)
    below=v.searchsorted(a,side='left');above=v.searchsorted(b,side='right')
    lo+=int(n[:below].sum());hi+=int(n[above:].sum());total+=int(n.sum())
    low=min(low,float(np.clip(v[0],a,b)));high=max(high,float(np.clip(v[-1],a,b)))
   assert total==tr.sum()*2048**2-t[tr,0,3].sum()
   summary.append(dict(scheme=scheme,channel=channel,valid=total,below=lo,above=hi,clipped_fraction=(lo+hi)/total,output_db=[low,high],
    train_median_ref=float(refs[j]) if 'median' in scheme else None,pooled_bounds=pooled.tolist() if 'pooled' in scheme else None))
 return summary
def compute():
 rs=list(rows())
 with np.load(out/'features.npz') as z:
  t=z['data']
  assert list(z['ids'])==[r['sample_id'] for r in rs]
  dtypes=collections.Counter(z['dtype'].tolist())
 sp=np.array([r['dataset_split'] for r in rs])
 cl=np.array([r['class'] for r in rs])
 assert np.array_equal(t[:,1:,4].sum(1),[int(r['positive_pixels']) for r in rs])
 assert np.array_equal(t[:,1:,:5].sum(1),t[:,0,:5])
 counts=[];lr=[];invalid=[];positive=[]
 for split,k in itertools.product(splits,classes):
  g=[r for r in rs if r['dataset_split']==split and r['class']==k]
  counts.append(dict(split=split,label=k,rows=len(g),products=len(set((r['source_record'],r['archive'],r['archive_member']) for r in g)),
   ids=len(set(r['sample_id'] for r in g)),hashes=len(set(r['image_sha256'] for r in g)),records=sorted(set(r['source_record'] for r in g)),
   archives=sorted(set(r['archive'] for r in g)),tiles=64*len(g)))
 for unit,pixels,x in [('product',2048**2,t[:,:1]),('tile',256**2,t[:,1:])]:
  for split in splits:
   selected=x[sp==split].reshape(-1,15)
   invalid.append(dict(unit=unit,split=split,n=len(selected),over10=int((selected[:,3]>.1*pixels).sum()),empty=int((selected[:,3]==pixels).sum()),
    counts={k:dict(total=int(selected[:,i].sum()),affected=int((selected[:,i]>0).sum()),distribution=dist(selected[:,i])) for i,k in enumerate(['nan','inf','zero','invalid'])},fraction=dist(selected[:,3]/pixels)))
   for k in classes:
    v=x[(sp==split)&(cl==k),:,4].ravel()/pixels
    positive.append(dict(unit=unit,split=split,label=k,n=len(v),fraction=dist(v),empty=int((v==0).sum()),below1=int((v<.01).sum()),mean=float(v.mean())))
  for a,b in itertools.combinations(classes,2):
   def group(split):
    mask=(sp==split)&np.isin(cl,[a,b])
    q=x[mask,:,5:].reshape(-1,10)
    y=np.repeat(cl[mask]==a,x.shape[1])
    valid=np.isfinite(q).all(1)
    return q[valid],y[valid]
   tr,y=group('TRAIN'); va,yv=group('VAL')
   scores,it=logistic(tr,y.astype(float),va)
   lr.append(dict(unit=unit,positive=a,negative=b,train=len(y),val=len(yv),val_auc=auc(yv,scores),iterations=it))
 overlaps={}
 for name,fields in [('sample_id',['sample_id']),('product',['source_record','archive','archive_member']),('image_hash',['image_sha256'])]:
  a,b=[{'/'.join(r[k] for k in fields) for r in rs if r['dataset_split']==split} for split in splits]
  overlaps[name]=sorted(a&b)
 groups=collections.defaultdict(list)
 for r in rs:groups[(r['dataset_split'],r['image_sha256'])].append(r)
 dup=[dict(split=k[0],ids=[r['sample_id'] for r in g],same_mask=len(set(r['mask_sha256'] for r in g))==1) for k,g in groups.items() if len(g)>1]
 tiles=json.loads((out/'tile_overlap.json').read_text())
 by_id={r['sample_id']:i for i,r in enumerate(rs)}
 for which in ['zero_fill','with_valid_pixels']:
  overlaps[which]=[]
 for match in tiles['matches']:
  key,i,j=match['train'][0]
  overlaps['zero_fill' if t[by_id[key],1+i*8+j,2]==65536 else 'with_valid_pixels'].append(match)
 return dict(counts=counts,logistic=lr,overlap=overlaps,source_acquisition_overlap=None,within_split_duplicates=dup,
 unique_tile_hashes=[tiles['unique_train'],tiles['unique_val']],invalid=invalid,normalization=norms(rs,t),positive=positive,
 distribution_order=['min','p25','median','p75','p95','max'],cache_image_dtypes=dtypes)
def render(d):
 lines=['# REAL_S1 V1 | TRAIN and VAL data audit','']
 def note(s):lines.extend([s,''])
 def table(header,body):
  lines.extend(['| '+' | '.join(header)+' |','|'+'---|'*len(header)])
  for row in body:lines.append('| '+' | '.join(map(str,row))+' |')
  lines.append('')
 def pct(x):return f'{100*x:.5f}%'
 def quant(v):return ' / '.join(f'{100*x:.5f}' for x in v)
 note('The index supplies archive products without original Sentinel-1 acquisition IDs. Product means one 2048 x 2048 cache image. Tile means one of its 64 non-overlapping 256 x 256 windows, indexed from the top left. Neither overlapping windows nor training-time crops are counted. Every distribution below gives min / P25 / median / P75 / P95 / max in percent.')
 note('## 1. Inventory and single-record flags')
 table(['Split','Class','Rows','Products','Unique IDs','Distinct indexed images','Tiles','Single record (flag)'],[[x['split'],x['label'],x['rows'],x['products'],x['ids'],x['hashes'],x['tiles'],', '.join(x['records'])] for x in d['counts']])
 note('All three classes are flagged. Oil is exclusive to record 8346860. Both negative classes come from 8253899, in separate archives. Actual stored image dtype counts are '+str(dict(d['cache_image_dtypes']))+'.')
 note('## 2. Can channel statistics separate the classes?')
 table(['Positive class','Negative class','TRAIN tiles','VAL tiles','Tile AUROC','TRAIN products','VAL products','Product AUROC'],[[x['positive'],x['negative'],x['train'],x['val'],f"{x['val_auc']:.6f}",y['train'],y['val'],f"{y['val_auc']:.6f}"] for x,y in zip(d['logistic'][3:],d['logistic'][:3])])
 note('Independent binary logistic regressions use raw cached VH and VV mean, median, population standard deviation, P5 and P95 on jointly valid pixels. No archive fields, IDs, mask values or coordinates enter the model. All windows inherit their product class, even when the window mask is empty. Empty-validity windows are excluded. Standardization uses only the corresponding TRAIN pair. Newton optimization minimizes summed logistic loss plus half the squared non-intercept coefficient norm, without class weighting or tuning. VAL AUROC gives ties half credit. Product scores use a separate fit to whole-image statistics.')
 note('Above-chance separation shows that a simple statistical cue is available. This design cannot distinguish archive artifacts from physical SAR differences, or establish whether a segmentation model used the cue. Tiles from a shared product are dependent.')
 note('## 3. Cross-split overlap')
 table(['Identity','Shared count','Shared items'],[[k,len(v),'[Full list](audit.json)' if v else 'None'] for k,v in d['overlap'].items()]+[['Original acquisition','Unknown','No source scene key']])
 for k in ['zero_fill','with_valid_pixels']:
  group=d['overlap'][k]
  if group:
   for split in ['train','val']:
    hits=[tile for g in group for tile in g[split]]
    note(f'{k} shared content, {split.upper()} — {len(hits)} windows in {len(set(i[0] for i in hits))} products. See [tile identities](tile_overlap.json) for IDs and coordinates.')
 if d['overlap']['zero_fill']:note('Entirely zero-filled matches carry no valid SAR signal. They cannot establish a common source scene.')
 note('Product identity combines source record, archive and member. Image SHA-256 comes from the index. Tile identity compares SHA-256 of ordered, unnormalized, two-channel float32 pixels. Shared tile groups include product IDs and zero-based row and column in audit.json. Exact identity cannot detect shifted, partially overlapping or differently processed views. Within-split identical image hashes: '+str(d['within_split_duplicates'])+'. All rows retained.')
 note('## 4. Invalid pixels')
 table(['Unit','Split','N','NaN pixels','Inf pixels','Zero-fill pixels','Invalid % distribution','Above 10%','No valid pixels'],[[x['unit'],x['split'],x['n'],*[x['counts'][k]['total'] for k in ('nan','inf','zero')],quant(x['fraction']),x['over10'],x['empty']] for x in d['invalid']])
 note('A location is invalid if either channel is nonfinite or both channels are exactly zero. This uses the joint-zero convention in ml/data/real/scene_norm.py. A single zero or a near-zero value is not classified as fill. The NPZ has no independent no-data flag. Categories can overlap, and the invalid fraction uses their union. Per-tile counts are in tiles.csv.')
 note('## 5. Normalization evidence on TRAIN only')
 table(['Scheme','Channel','Valid pixels','Below','Above','Clipped %','Output range (dB)','Median reference (dB)'],[[x['scheme'],x['channel'],x['valid'],x['below'],x['above'],pct(x['clipped_fraction']),' to '.join(f'{a:.5f}' for a in x['output_db']),'-' if x['train_median_ref'] is None else f"{x['train_median_ref']:.5f}"] for x in d['normalization']])
 note('Valid pixel counts weight the pooled fractions. Only strict excursions count as clipped. Percentiles use linear interpolation per channel. Both per-product and pooled TRAIN limits are shown to expose the effect of percentile scope. Raw clipping uses [-50,10]. Scene median subtracts each valid product median, adds the median of TRAIN product medians per channel, then clips to [-50,10] as in scene_norm.py. Ranges are after clipping, before any additional scaling.')
 note('## 6. Positive pixel coverage')
 table(['Unit','Split','Class','N','Mean','Positive % distribution','Empty','Below 1% incl. empty'],[[x['unit'],x['split'],x['label'],x['n'],pct(x['mean']),quant(x['fraction']),x['empty'],x['below1']] for x in d['positive']])
 note('Denominator is the entire mask area of each unit. Foreground counts were reconciled against the index for every product. An empty window inside an oil product retains its archive label for check 2.')
 note('## Decisions for review')
 for msg in d['decisions']:lines.append('- '+msg)
 return '\n'.join(lines)+'\n'
def export():
 with np.load(out/'features.npz') as z: t=z['data']
 with (out/'tiles.csv').open('x',newline='') as f:
  w=csv.writer(f)
  w.writerow(['sample_id','split','class','tile_row','tile_col','nan','inf','zero_fill','invalid','positive','positive_fraction']+[c+'_'+v for c in ['VH','VV'] for v in ['mean','median','std','p05','p95']])
  for r,table in zip(rows(),t):
   for j,v in enumerate(table[1:]):
    w.writerow([r['sample_id'],r['dataset_split'],r['class'],j//8,j%8,*map(int,v[:5]),v[4]/65536,*[format(x,'.10g') if np.isfinite(x) else '' for x in v[5:]]])
if __name__=='__main__':
 d=compute()
 d['shared_tile_summary']={k:{side:{'tiles':sum(len(g[side]) for g in d['overlap'][k]),'products':len({a[0] for g in d['overlap'][k] for a in g[side]})} for side in ['train','val']} for k in ['zero_fill','with_valid_pixels']}
 d['decisions']=['Do the source-confounded comparisons warrant an additional dataset with all classes in each acquisition group?',
 'How should the duplicate TRAIN pair be handled, and what source metadata is needed before claiming split independence?',
 'Should zero-fill or low-validity windows be excluded, masked or retained?',
 'Which normalization scheme and percentile scope should a future controlled experiment compare?',
 'How should empty and sparse windows from oil products be sampled and labeled?']
 d['definitions']=dict(tile='256x256 non-overlapping, full product grid',product='2048x2048 cache image',invalid='either channel nonfinite or both exactly zero',positive='mask foreground / total pixels',features='per-channel valid mean, median, population std, P5, P95',classifier='pairwise logistic L2=1 unpenalized intercept, standardized on TRAIN',normalization='TRAIN valid only, strict clipping, ranges in dB')
 md=render(d)
 with (out/'audit.json').open('x') as f:json.dump(d,f,indent=2,allow_nan=False)
 with (out/'DATA_AUDIT.md').open('x',encoding='utf8') as f:f.write(md)
 export()

