"""Immutable per-stage training limits. Bench caps sum to 500 per model."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Stage:
    key:str
    batch:int
    epochs:int
    lr:float
    patience:int
    bench:int
    mode:str='translation'
    minimum:int=1
    drop:bool=False
    def interval(self,n):
        if self.key=='diffusion':return 10000
        return n//self.batch if self.drop else math.ceil(n/self.batch)
    def limit(self,n):
        return self.interval(n)*self.epochs
PLANS={
    'scPair':[Stage(m,130,50,.001,10,250) for m in ('r2a','a2r')],
    'MultiVI':[Stage('joint',128,100,.0001,15,500,minimum=51)],
    'JAMIE':[Stage('joint',512,100,.001,15,500,minimum=20,drop=True)],
    'multiDGD':[Stage('joint',128,100,.0001,10,500,minimum=50)],
    'scDAU':[Stage('rna',32,50,.001,10,100,'native',drop=True),
             Stage('atac',32,50,.001,10,100,'native',drop=True),
             Stage('dae',32,30,.001,10,100,'native',drop=True),
             Stage('r2a',32,20,.0001,5,100),Stage('a2r',32,20,.0001,5,100)],
    'scDiffusion-X':[Stage('ae',256,50,.001,10,150,'native'),
                     # 15 validation intervals, with a conditional extension up to 30.
                     Stage('diffusion',64,15,.0001,6,350,minimum=10,drop=True)]
}
for stages in PLANS.values():
    assert sum(s.bench for s in stages)==500

