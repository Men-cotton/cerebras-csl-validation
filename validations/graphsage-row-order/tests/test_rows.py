"""All captures constructed in this file are synthetic host tests, never timing evidence."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plan import CASE, ID, P, C, remap, mapping, packets, metrics
from validate_rows import (ARMS, SEQUENCE, materialize, prove, audit, reference, digest, npz,
                           save, sha, host)
from host_probe import probe
from launch import staged_files, verify_build


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder=Path(tmp.name)/'case'
        cls.data,cls.case,cls.original=materialize(cls.folder)
        cls.original_input=cls.data['base'][0]
        cls.nodes=np.load(cls.original/'node_ids.npy',allow_pickle=False)
        cls.base,cls.refs=reference(cls.original)

    def test_assignment(self):
        b=self.original_input
        u,_,v=packets(b)
        self.assertEqual(np.count_nonzero((u==0)&(v%C!=0)),85)
        for arm in ARMS:
            a,_=self.data[arm]
            m=metrics(a)
            self.assertEqual((m['packets'],m['x_nnz'],m['max_tx'],m['max_rx']),(5232,49216,92,111))
            placed=arm in ('place','both')
            self.assertEqual((m['x']['peak'],m['y']['peak'],m['y']['packet_hops'],m['max_x_nnz']),
                             (85,63,24148,156) if placed else (236,160,57710,215))
        self.assertEqual(len(staged_files(self.folder)),9)
        self.assertTrue(all(p.is_file() for p in staged_files(self.folder).values()))
        self.assertEqual([self.case['modes'][k]['metrics']['y']['prefix'][2] for k in ARMS],[127,90,37,52])

    def test_host_projections_and_graph(self):
        errors=probe(self.data,self.refs)
        self.assertEqual(len(errors),8)
        self.assertLess(max(e['logits'] for e in errors.values()),2e-5)

    def test_faults(self):
        for i,j in [(0,48),(16,48),(32,48),(1,2)]:
            bad=ID.copy()
            bad[i],bad[j]=bad[j],bad[i]
            with self.assertRaises(ValueError):
                mapping(bad)
        bad=ID.copy()
        bad[3]=19
        with self.assertRaises(ValueError):
            mapping(bad)
        who=self.data['place'][1]
        a,o=remap(self.original_input,who,True)
        x=self.refs[1.][1]['original']['x']
        for k,i in [('packet_template',0),('packet_template',1),('tx_slot',0),
                    ('edge_src',2),('x_ptr',4),('x_col',0),('split_info',1)]:
            a[k][0,i]^=1
            with self.assertRaises(ValueError,msg=k):
                prove(self.original_input,a,who,o,self.nodes,x)
            a[k][0,i]^=1
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'build.json'
            save(path,dict(artifact='fake',release='wrong'))
            with self.assertRaisesRegex(ValueError,'compile-to-run'):
                verify_build(path)

    def test_synthetic_return_path(self):
        # Transform the saved A frame and use FP64-derived test data for half-A.
        # Deliberately preserve the old timestamps so every test delta is zero.
        cap=self.folder.parent/'mock'
        cap.mkdir()
        mock=dict(backend='mock',status='completed',startup_count=1,
                  case_sha256=sha(self.folder/'case.json'),modes={})
        witness=npz(CASE/'sim/split-1.npz')
        for mode in SEQUENCE:
            key=mode.rstrip('2')
            a,who=self.data[key]
            _,order=remap(self.original_input,who,key in ('rotate','both'))
            initial={k:digest(v) for k,v in a.items()}
            trials=[]
            for i,s in enumerate((1.,.5,1.),1):
                raw={k:v[who].copy() for k,v in witness.items()}
                raw['stats'][:,4]=a['x_ptr'][:,-1].astype(np.uint32)*32
                wire=raw['packet_template'].reshape(P,92,10)
                wire[:]=wire[ID[:,None],order]
                wire[:,:,:2]=a['packet_template'].reshape(P,92,10)[:,:,:2]
                if s==.5:
                    exp,ctx=self.refs[s]
                    for k in ('pre','hidden','logits'):
                        raw[k]=exp[k][who].astype('f4')
                    raw['stats'][:,9]=exp['stats'][who,9]
                    src=raw['hidden'].reshape(P,6,16)@ctx['original']['wn1']
                    p,j,_=packets(a)
                    wire[p,j,2:9]=src[p,a['tx_slot'][p,j]].view('u4')
                path=cap/f'{mode}-{i}.npz'
                np.savez_compressed(path,**raw)
                final=dict(initial,packet_template=digest(raw['packet_template']),
                           x_val=digest(a['x_val']*np.float32(s)))
                trials.append(dict(frame=i,scale=s,raw_sha256=sha(path),final=final))
            mock['modes'][mode]=dict(initial=initial,frames=trials)
        save(cap/'capture.json',mock)
        result=audit(self.folder,cap,'mock')
        for diff in result['peak_delta_vs_base_in_execution_halves'].values():
            self.assertFalse(np.any(diff))
        mock['modes']['base']['frames'][0]['raw_sha256']='invalid'
        save(cap/'capture.json',mock)
        with self.assertRaisesRegex(ValueError,'raw capture binding'):
            audit(self.folder,cap,'mock')
