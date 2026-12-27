"""Screen formulations. No trainer, manifest or split imports."""
import torch
from torch import nn
from torch.nn import functional as F
from ml.models.unet import UNetBaseline
from ml.models.segformer import SegFormer
from ml.models.research.heads import ContrastiveProjectionHead, SceneClassificationHead

class Candidate(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.kind=c['kind']
        if self.kind=='A2':
            self.net=SegFormer(2,1,tuple(c['embed_dims']),c['decoder_dim'])
        else:
            self.net=UNetBaseline(2,1,c['base_features'])
        if self.kind=='A3':
            self.project=ContrastiveProjectionHead(512,c['hidden_dim'],c['projection_dim'])
            self.bank=None
        if self.kind=='A4':
            self.head=SceneClassificationHead(512,c['classes'],c['dropout'],c['pooling'])

    def head_stage(self):
        for module in (self.net.inc,self.net.down1,self.net.down2,self.net.down3,self.net.down4,self.project):
            module.requires_grad_(False)
            module.eval()
        self.bank=None

    def contrast(self,x,classes):
        other=x.rot90(1,(2,3)) if self.c['augmentation']!='off' else x
        z=self.project(self.net.encode(torch.cat([x,other]))[-1])
        y=classes.repeat(2)
        keys,labels=z,y
        if self.bank is not None:
            keys=torch.cat([z,self.bank[0]])
            labels=torch.cat([y,self.bank[1]])
        sim=z@keys.T/self.c['temperature']
        self_mask=torch.eye(len(z),len(keys),device=x.device,dtype=torch.bool)
        positive=(y[:,None]==labels[None,:]) & ~self_mask
        lp=F.log_softmax(sim.masked_fill(self_mask,-1e9),dim=1)
        limit=self.c['queue_size']
        self.bank=(keys.detach()[:limit],labels.detach()[:limit])
        return -self.c['lambda_contrastive']*((lp*positive).sum(1)/positive.sum(1)).mean()

    def bag(self,vec,k):
        bags=vec.reshape(-1,k,vec.shape[1])
        weights=self.head._attn_pool(bags).softmax(1)
        return self.head.classifier((weights*bags).sum(1))

    def objective(self,x,y,labels,pre,pw):
        if pre:
            return self.contrast(x,labels)
        if self.kind=='A4':
            k=self.c['crops_per_scene']
            vec=self.net.encode(x)[-1].mean((2,3))
            return self.c['lambda_scene']*F.cross_entropy(self.bag(vec,k),labels[::k])
        raw=self.net(x)
        p=raw.sigmoid()
        bce=F.binary_cross_entropy_with_logits(raw,y,pos_weight=pw)
        dims=(1,2,3)
        return bce+1-((2*(p*y).sum(dims)+1e-6)/((p+y).sum(dims)+1e-6)).mean()

    def scores(self,x):
        if self.kind!='A4':
            return self.net(x).sigmoid(),None
        feat=self.net.encode(x)[-1]
        logits=self.head.classifier(feat.permute(0,2,3,1)).permute(0,3,1,2)
        return F.interpolate(logits,size=x.shape[-2:],mode='bilinear',align_corners=False).softmax(1)[:,:1],feat.mean((2,3))

