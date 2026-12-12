"""Offline proof and paired return audit for column-preserving GraphSAGE placement."""
from pathlib import Path
import sys
import json
import numpy as np

from plan import CASE, PAIR, ID, HERE, P, C, R, L, mapping, metrics, packets, remap, shard_sizes

sys.path.insert(0, str(PAIR))
sys.path.insert(1, str(PAIR.parent/'graphsage-resident-templates'))
import appliance as parent
import saved_audit as host
from paired_audit import check_device_frame, compare_fields, require
from paired_worker import sha, digest, save

PIN='fb1e11368d1ba80e72f8dee73e7c093e41ba8a7dbc2c56cbe32875beae996d1e'
PLAN='57b8b0466a732be2259daaa89c1999921c128981b91782429fe037be2b3b2990'
SEQUENCE=('base','rotate','both','place','place2','both2','rotate2','base2')
ARMS=SEQUENCE[:4]


def load(p):
    return json.loads(p.read_text())


def npz(p):
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def prove(a,b,who,order,nodes,x):
    """Check the logical recurrence without trusting the placement encoder."""
    where=mapping(who)
    require(set(a)==set(b),'input inventory')
    for k in a:
        require(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype,'shape or dtype '+k)
        if k not in {'x_ptr','x_col','x_val','tx_slot','packet_template'}:
            require(host.exact(a[k],b[k][where]),'changed logical '+k)
    valid=nodes[who].reshape(R,C*L)
    require(np.array_equal(np.sort(valid[valid>=0]),np.arange(len(x))),'lost owner')
    # Reconstruct every feature from the dense checkpoint, including padding and column stride.
    for y,row in enumerate(valid):
        dense=x[np.maximum(row,0)].copy()
        dense[row<0]=0
        for c in range(C):
            p=C*y+c
            i,j=np.nonzero(dense[:,c::C])
            ptr=np.r_[0,np.bincount(i,minlength=C*L).cumsum()]
            require(np.array_equal(ptr,b['x_ptr'][p]),'wrong feature offsets')
            require(np.array_equal(j,b['x_col'][p,:len(j)]) and
                    host.exact(dense[i,c+j*C],b['x_val'][p,:len(j)]),'wrong feature bytes')
            require(not np.any(b['x_col'][p,len(j):]) and
                    not np.any(b['x_val'][p,len(j):].view('u4')),'feature padding')
    old_t=a['packet_template'].reshape(P,92,10)
    new_t=b['packet_template'].reshape(P,92,10)
    require(not new_t[:,:,2:].any(),'initial payload')
    u,j,v=packets(b)
    tags=new_t[u,j,1].astype(int)
    require(np.all((tags>=L)&(tags<L+b['counts'][v,1])) and
            np.unique(v*256+tags).size==len(u),'missing or duplicate receive')
    require(np.array_equal(np.bincount(v,minlength=P),b['counts'][:,1]),'incomplete receive set')
    for p,old in enumerate(who):
        n=int(b['counts'][p,0])
        perm=order[p,:n]
        require(np.array_equal(np.sort(perm),np.arange(n)),'send order is not a bijection')
        require(not np.any(new_t[p,n:]) and not np.any(b['tx_slot'][p,n:]),'tx padding')
        require(np.array_equal(b['tx_slot'][p,:n],a['tx_slot'][old,perm]) and
                np.array_equal(new_t[p,:n,1],old_t[old,perm,1]),'source or tag changed')
        oldh=old_t[old,perm,0].astype(int)
        dest=((oldh>>8 & 4095)-1)*C+(oldh>>20)-4
        require(np.array_equal(dest,who[v[u==p]]),'changed logical destination')
        slots=b['tx_slot'][p,:n]
        require(np.all(slots<L) and np.all(nodes[old,slots]>=0),'invalid transmitted owner')
    require(np.array_equal(shard_sizes(a)[who].reshape(R,C,C).sum(1).ravel(),b['x_ptr'][:,-1]),
            'feature work accounting')


def materialize(folder):
    """Run the original release gate before deriving any new placement."""
    doc,cert,original=parent.references(CASE,PIN)
    require(sha(HERE/'selected.json')==PLAN,'unexpected row map')
    plan=load(HERE/'selected.json')
    a=npz(CASE/'split.npz')
    nodes=np.load(original/'node_ids.npy',allow_pickle=False)
    x=npz(original/'input_model.npz')['x']
    folder.mkdir(parents=True,exist_ok=False)
    arms={}
    data={}
    for key in ARMS:
        who=np.array(plan['who']) if key in ('place','both') else ID
        b,order=remap(a,who,key in ('rotate','both'))
        prove(a,b,who,order,nodes,x)
        if key=='base':
            require(all(host.exact(a[k],b[k]) for k in a),'changed control')
        measured=metrics(b)
        if key=='place':
            require(measured==plan['metrics'],'search certificate')
        file=folder/(key+'.npz')
        np.savez_compressed(file,**b)
        arms[key]=dict(file=file.name,inputs_sha256=sha(file),metrics=measured)
        data[key]=(b,who)
    for k in SEQUENCE[4:]:
        arms[k]=arms[k[:-1]]
    case=dict(params=doc['params'],inputs=doc['inputs'],outputs=doc['outputs'],flags=doc['flags'],
              entry_barrier_clocks=True,mode_order=list(SEQUENCE),modes=arms,
              source_release=PIN,plan=PLAN,original_case_sha256=cert['case_sha256'])
    save(folder/'case.json',case)
    return data,case,original


def reference(original):
    manifest=host.load(original)
    inputs=npz(original/'inputs.npz')
    return manifest,{s:host.independent_expected(original,manifest,dict(inputs,x_val=inputs['x_val']*np.float32(s)),s)
                     for s in (1.,0.5)}


def check_frame(base,ref,a,who,raw):
    expected,ctx=ref
    # The original split audit accounts for 105 moved incidences and the two-hop return.
    # Feature shards are rebuilt and therefore the X counter follows physical rows.
    mapped={k:v[who].copy() for k,v in expected.items()}
    mapped['stats'][:,4]=a['x_ptr'][:,-1].astype(np.uint32)*32
    context=dict(ctx,nodes=ctx['nodes'][who])
    doc=load(CASE/'case.json')
    frame,hops=check_device_frame(host,base,doc,'split',a,raw,(mapped,context))
    require(hops==46,'split word-hops')
    return frame


def audit(folder,capture,backend):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        data,case,original=materialize(Path(tmp)/'repacked')
        # Replaying on another host can produce a different deflate stream.
        # Bind the submitted compressed bytes, and compare the regenerated tensor bytes.
        submitted=load(folder/'case.json')
        for key in ARMS:
            file=folder/(key+'.npz')
            current=npz(file)
            expected=data[key][0]
            require(set(current)==set(expected) and all(host.exact(v,current[k]) for k,v in expected.items()),
                    'placement contents')
            case['modes'][key]['inputs_sha256']=sha(file)
        require(submitted==case,'frozen case binding')
    report=load(capture/'capture.json')
    require(report['backend']==backend and report['startup_count']==1 and report['status']=='completed'
            and list(report['modes'])==list(SEQUENCE) and report['case_sha256']==sha(folder/'case.json'),
            'incomplete single-load capture')
    base,refs=reference(original)
    witness=npz(CASE/'sim/split-1.npz')
    first={}
    results={}
    for mode in SEQUENCE:
        key=mode.rstrip('2')
        arrays,who=data[key]
        where=mapping(who)
        row=report['modes'][mode]
        entry=case['modes'][mode]
        require(sha(folder/entry['file'])==entry['inputs_sha256'],'case inputs changed')
        initial={k:digest(a) for k,a in arrays.items()}
        require(row['initial']==initial and [f['scale'] for f in row['frames']]==[1.,.5,1.],
                'initial readback or scale order')
        frames=[]
        for i,meta in enumerate(row['frames'],1):
            path=capture/f'{mode}-{i}.npz'
            require(i==meta['frame'] and meta['raw_sha256']==sha(path),'raw capture binding')
            raw=npz(path)
            scale=meta['scale']
            final=dict(initial,x_val=digest(arrays['x_val']*np.float32(scale)),
                       packet_template=digest(raw['packet_template']))
            require(meta['final']==final,'input readback changed')
            f=check_frame(base,refs[scale],arrays,who,raw)
            if mode=='base':
                if scale==1.:
                    compare_fields(raw,witness)
                first[i]=raw
            for k in ('pre','hidden','logits','traffic'):
                require(host.exact(raw[k][where],first[i][k]),'logical mismatch '+k)
            if i==1:
                original_a=raw
            if i==3:
                compare_fields(raw,original_a)
            peaks=np.array(f['per_pe_cycles'])
            coord=int(peaks.argmax())
            frames.append(dict(scale=scale,frame=i,raw_sha256=sha(path),peak=int(peaks.max()),
                               peak_xy=[coord%C,coord//C],logical_peak=int(who[coord]),**f))
        results[mode]=frames
    deltas={}
    for k in ('rotate','place','both'):
        deltas[k]=[[results[k+suffix][i]['peak']-results['base'+suffix][i]['peak']
                    for i in range(3)] for suffix in ('','2')]
    return dict(backend=backend,source_release=PIN,plan=PLAN,frames=results,
                peak_delta_vs_base_in_execution_halves=deltas)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--capture',type=Path)
    p.add_argument('--backend',choices=('hardware','simulator'),default='hardware')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.capture:
        if not args.output:
            p.error('--output is required with --capture')
        save(args.output,audit(args.folder,args.capture,args.backend))
    else:
        data,case,_=materialize(args.folder)
        print(json.dumps({k:case['modes'][k]['metrics'] for k in data},indent=2))
