"""Shared streaming accumulator for nonnegative cell scores. No per-cell export."""
import numpy as np
import torch
from scipy import sparse
from common import check

def relative(a, idf=None):
    if idf is not None:
        a = a / idf
    den = a.sum(1,keepdim=True)
    return a / torch.where(den>0,den,torch.ones_like(den))

def groups(d,s,nd,ns):
    ids = d.astype(np.int64)*ns + s
    n = np.bincount(ids,minlength=nd*ns).reshape(nd,ns)
    return ids,n

def add_groups(out,ids,block):
    # Sum on CPU in fixed cell order, no non-deterministic GPU scatter.
    ix,k = np.unique(ids,return_inverse=True)
    w = sparse.csr_matrix((np.ones(len(k)),(k,np.arange(len(k)))),shape=(len(ix),len(k)))
    out[ix] += w @ block.cpu().numpy()

def average(sums,n):
    return (sums/np.maximum(1,n.reshape(-1,1))).reshape(*n.shape,-1)


class GroupPanel:
    """Accept batches in original row order or disjoint index sets from scPopFlow."""
    def __init__(self,d,s,nd,ns,width,device="cpu",idf=None):
        self.ids,self.counts = groups(d,s,nd,ns)
        self.shape = (len(d),width)
        self.dtype = np.dtype("float32")
        self.sums = np.zeros((nd*ns,width),dtype=np.float64)
        self.device = device
        self.seen = np.zeros(len(d),dtype=bool)
        self.idf = idf
        self.zero_rows = 0
        if idf is not None:
            check(idf.shape==(width,) and bool(torch.isfinite(idf).all()) and bool((idf>0).all()),
                  "Invalid fitted IDF")

    def __setitem__(self,index,values):
        ids = self.ids[index]
        check(values.shape==(len(ids),self.shape[1]) and not self.seen[index].any(),
              "Invalid prediction batch")
        if not isinstance(index,slice):
            check(len(np.unique(index))==len(ids),"Repeated index")
        for i in range(0,len(ids),512):
            sl = slice(i,i+512)
            x = torch.as_tensor(values[sl],dtype=torch.float32,device=self.device)
            check(bool(torch.isfinite(x).all()) and bool((x>=0).all()),"Invalid raw profile")
            p = relative(x,self.idf)
            self.zero_rows += int((p.sum(1)==0).sum())
            add_groups(self.sums,ids[sl],p)
        self.seen[index] = True

    def result(self):
        check(self.seen.all(),"Some source cells were omitted")
        out = average(self.sums,self.counts)
        check(np.isfinite(out).all() and np.isclose((out.sum(2)*self.counts).sum(),
              self.shape[0]-self.zero_rows,rtol=2e-6),"Group mass mismatch")
        return out
