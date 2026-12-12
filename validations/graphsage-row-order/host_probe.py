"""An FP32 host oracle driven by the actual sparse arrays, tags and MP headers.
No timing, compiler or device behavior is modeled.
"""
import numpy as np
from plan import P,C,R,L,T,packets,mapping
from validate_rows import require, ARMS, materialize, reference


def forward(a,scale):
    # Decode the complete row feature panels before the two graph layers.
    dense=np.zeros((P,C*L,90),np.float32)
    pe,slot=np.where(np.arange(215)<a['x_ptr'][:,-1,None])
    idx=np.repeat(np.arange(P*C*L),np.diff(a['x_ptr'].astype(int),axis=1).ravel())%(C*L)
    dense[pe,idx,a['x_col'][pe,slot]]=a['x_val'][pe,slot]*np.float32(scale)
    weights=a['paired0'].reshape(P,2,90,2,8).transpose(0,2,3,1,4).reshape(P,90,32)
    pair=(dense@weights).reshape(R,C,C*L,32).sum(1).reshape(P,L,2,16)
    u,j,v=packets(a)
    tags=a['packet_template'].reshape(P,92,T+2)[u,j,1]
    src=a['tx_slot'][u,j]
    valid=a['slots']!=65535
    row,dst=np.where(np.arange(175)<a['edge_ptr'][:,-1,None])
    dest=np.repeat(np.arange(P*L),np.diff(a['edge_ptr'].astype(int),axis=1).ravel())%L
    out={}
    for layer,width in enumerate((16,7)):
        if layer:
            pair=(out['hidden']@a['paired1'].reshape(P,16,16)).reshape(P,L,2,8)[:,:,:,:7]
        cache=np.zeros((P,170,width),np.float32)
        cache[:,:L]=pair[:,:,0]
        cache[v,tags]=pair[u,src,0]
        value=np.zeros((P,L,width),np.float32)
        np.add.at(value,(row,dest),cache[row,a['edge_src'][row,dst]])
        lo,hi=a['split_info'][32,1:]
        partial=np.zeros(width,np.float32)
        for i in a['edge_src'][32,lo:hi]:
            partial+=cache[32,i]
        value[0,0]+=partial
        weight=np.zeros((P,L),np.float32)
        active=np.diff(a['edge_ptr'].astype(int),axis=1)>0
        owner=np.where(active)[0]
        weight[active]=a['edge_weight'][owner,a['edge_ptr'][:,:-1][active]]
        value=pair[:,:,1]+value*weight[:,:,None]+a['b'+str(layer)][:,None,:]
        value[~valid]=0
        if not layer:
            out['pre']=value
            h=np.maximum(value,0)
            norm=np.linalg.norm(h,axis=2,keepdims=True)
            out['hidden']=h/np.where(norm>0,norm,1)
        else:
            out['logits']=value
    return out


def probe(data,refs):
    result={}
    for s in (1.,.5):
        reference_frame=None
        expected=refs[s][0]
        for key in ARMS:
            a,who=data[key]
            y=forward(a,s)
            err={}
            for name,value in y.items():
                mapped=value[mapping(who)].reshape(P,-1)
                np.testing.assert_allclose(mapped,expected[name],atol=2e-5,rtol=2e-4)
                err[name]=float(np.max(abs(mapped-expected[name])))
                if reference_frame is not None:
                    np.testing.assert_array_equal(mapped.view('u4'),reference_frame[name].reshape(P,-1).view('u4'))
            np.testing.assert_array_equal(y['logits'][mapping(who)].argmax(2),
                                          expected['logits'].reshape(P,L,7).argmax(2))
            if reference_frame is None:
                reference_frame=y
            result[f'{key}-{s}']=err
    return result


if __name__=='__main__':
    import tempfile,json
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        data,_,original=materialize(Path(tmp)/'host')
        print(json.dumps(probe(data,reference(original)[1]),indent=2))
