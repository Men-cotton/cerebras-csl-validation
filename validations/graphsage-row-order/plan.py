"""Change physical PE rows and MP emission order while preserving numerical order."""
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
PAIR=HERE.parent/'graphsage-native-hub-pair'
CASE=PAIR/'cases/r32-dual-entry'
C,R,L,T=16,32,6,8
P=C*R
ID=np.arange(P)


def packets(a):
    u,j=np.where(np.arange(92)<a['counts'][:,0,None])
    h=a['packet_template'].reshape(P,92,10)[u,j,0].astype(int)
    x,y=(h>>20)-4,((h>>8)&4095)-1
    if not (np.all((x>=0)&(x<C)&(y>=0)&(y<R)) and
            np.array_equal(h&255,9+np.where(y<u//C,128,np.where(y>u//C,64,0)))):
        raise ValueError('invalid header')
    return u,j,y*C+x


def metrics(a):
    u,j,v=packets(a)
    if not np.array_equal(a['counts'][:,1],np.bincount(v,minlength=P)):
        raise ValueError('send/receive mismatch')
    x,y=u%C,u//C
    dx,dy=v%C,v//C
    result=dict(packets=len(u), max_tx=int(a['counts'][:,0].max()),max_rx=int(a['counts'][:,1].max()),
                x_nnz=int(a['x_ptr'][:,-1].sum()),max_x_nnz=int(a['x_ptr'][:,-1].max()))
    for name,s,d,r,width in [('x',x,dx,y,C),('y',y,dy,dx,R)]:
        # Each physical direction has its own counter. One packet = header + tag + 8 lanes.
        i,k=np.where((np.minimum(s,d)[:,None]<=np.arange(width-1)) &
                     (np.arange(width-1)<np.maximum(s,d)[:,None]))
        cells=(r[i]*width+k)*2+(s[i]>d[i])
        peak=lambda mask: int(np.bincount(cells[mask]).max(initial=0))
        result[name]=dict(packet_hops=len(i),peak=peak(j[i]>=0),
                          prefix=[peak(j[i]<b) for b in (1,2,4,8,16)],
                          block4=int(np.bincount(cells+2*P*(j[i]//4)).max()))
    return result


def mapping(who):
    # who[new PE] is the old logical owner. The router path at x=0 stays put.
    if (who.shape!=(P,) or who.dtype.kind not in 'iu' or not np.array_equal(np.sort(who),ID)
        or np.any(who%C!=ID%C) or np.any(who[[0,16,32]]!=[0,16,32])):
        raise ValueError('not a column-preserving bijection with pinned hub path')
    return np.argsort(who)


def shard_sizes(a):
    return np.diff(a['x_ptr'].astype(int)[:,::L],axis=1).reshape(R,C,C).transpose(0,2,1).reshape(P,C)


def remap(a,who,spread):
    where=mapping(who)
    out={n:x[who].copy() for n,x in a.items()}
    if not np.array_equal(who,ID):
        # A feature shard covers all 16 owner blocks in its row, not just its own vertices.
        old=who.reshape(R,C)//C
        for name in ('x_ptr','x_col','x_val'):
            out[name].fill(0)
        for pe in range(P):
            pos=0
            for c,y in enumerate(old[pe//C]):
                src=y*C+pe%C
                ptr=a['x_ptr'][src,c*L:(c+1)*L+1].astype(int)
                end=pos+ptr[-1]-ptr[0]
                if end>a['x_col'].shape[1]:
                    raise ValueError('X exceeds the existing allocation')
                out['x_ptr'][pe,c*L:(c+1)*L+1]=pos+ptr-ptr[0]
                for key in ('x_col','x_val'):
                    out[key][pe,pos:end]=a[key][src,ptr[0]:ptr[-1]]
                pos=end
    u,j,v=packets(a)
    sy,dy=where[u]//C,where[v]//C
    wire=out['packet_template'].reshape(P,92,T+2)
    wire[where[u],j,0]=((v%C+4)<<20)|((dy+1)<<8)|np.where(dy<sy,128,np.where(dy>sy,64,0))|(T+1)
    order=np.tile(np.arange(92),(P,1))
    if spread:
        # Shuffle only within groups of eight. Seed by logical sender, not new location.
        for p,owner in enumerate(who):
            n=int(out['counts'][p,0])
            for start in range(0,n,8):
                size=min(8,n-start)
                offset=((int(owner)+1)*2654435761+start*2246822519)&0xffffffff
                shift=((offset^(offset>>16))%size)
                order[p,start:start+size]=start+(np.arange(size)+shift)%size
        wire[:]=wire[ID[:,None],order]
        out['tx_slot'][:]=out['tx_slot'][ID[:,None],order]
    return out,order


def optimize(exe,seed,steps):
    a=dict(np.load(CASE/'split.npz',allow_pickle=False))
    u,_,v=packets(a)
    data='\n'.join(' '.join(map(str,b)) for b in shard_sizes(a))+'\n'
    data+=''.join(f'{i} {j}\n' for i,j in zip(u,v))
    values=subprocess.check_output([str(exe.resolve()),str(seed),str(steps)],input=data,text=True,timeout=120)
    who=np.array(list(map(int,values.split())))
    return dict(seed=seed,steps=steps,who=who.tolist(),metrics=metrics(remap(a,who,False)[0]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optimizer',type=Path)
    parser.add_argument('--steps',type=int,default=250000)
    parser.add_argument('--seed',type=int,default=43)
    args=parser.parse_args()
    print(json.dumps(optimize(args.optimizer,args.seed,args.steps)))
