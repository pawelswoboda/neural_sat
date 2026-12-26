import torch,sys,os
sys.path.insert(0,'.')
from nsat.solver import solve
from nsat.cnf import random_ksat
from nsat.decide import HeuristicPolicy
dev=sys.argv[1] if len(sys.argv)>1 else 'cpu'
stat={'calls':0,'bad_entries':0,'bad_trails':0,'trails':0,'bad_other_trails':0}
def fac(eng):
    pol=HeuristicPolicy(eng)
    orig=pol.decide
    def dec(e,trails,d):
        db=eng.db; L=db.lits; cl=torch.repeat_interleave(torch.arange(db.m,device=L.device),db.width)
        A=eng.assign[:,L>>1].long(); fal=((A>=0)&(A==(L&1))).long()
        cnt=torch.zeros((eng.B,db.m),dtype=torch.long,device=L.device).index_add_(1,cl,fal)
        bad=(cnt!=eng.fcnt[:,:db.m].long())
        stat['calls']+=1; stat['bad_entries']+=int(bad[trails].sum()); stat['bad_trails']+=int(bad[trails].any(1).sum()); stat['trails']+=trails.numel()
        stat['bad_other_trails']+=int(bad.any(1).sum())-int(bad[trails].any(1).sum())
        return orig(e,trails,d)
    pol.decide=dec
    return pol
for seed in (5,6):
    n=60; r=solve(n, random_ksat(n,int(4.26*n),3,seed=seed), B=8, d=6, policy_factory=fac, max_rounds=80, device=dev)
print(dev, os.environ.get('NSAT_BACKEND'), stat)
