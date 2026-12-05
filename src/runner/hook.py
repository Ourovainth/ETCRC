"""Request-scoped steering at the vLLM model head, single sequence, eager mode."""
import json
from pathlib import Path
import torch
from baseline58.cgrs_complete_v3 import choose
from baseline58.v2.sampling import Stream
import os
from baseline58.cgrs_cpu import IDS

ROOT=Path(__file__).resolve().parents[2]
CFG=json.loads(os.environ['ETCRC_PROTOCOL'])
SR=CFG['source']['trigger_ids']

def rpc_snapshot(stream):
    snapshot = stream.snapshot()
    snapshot['torch'] = str(snapshot['torch'])
    return snapshot

class AMCControls:
    def amc_begin(self, method, qid, probe_k, gate, snapshots, families):
        model=self.get_model()
        original=model.compute_logits
        assert not hasattr(self,'amc_active')
        history=([],[]); tokens=[]; events=[]; rows=[]; closed=False
        learned=method=='HiddenCheapTree'
        if learned and not hasattr(self,'tree_actor'):
            from .policy import Actor
            self.tree_actor=Actor(os.environ['ETCRC_CHECKPOINT'])
        trigger_ids=SR
        streams={}
        for k,s in snapshots.items():
            streams[k]=Stream(*s['identity'][1:]);streams[k].restore(s)
        think_limit=int(CFG['formal_main_budget']*CFG['think_ratio'])
        close_id=CFG['source']['close_think_id']
        def hooked(hidden,*args,**kwargs):
            nonlocal closed
            scores=original(hidden,*args,**kwargs)
            assert scores.shape[0]==hidden.shape[0]==1
            raw=scores[0]; step=len(tokens); top=int(raw.argmax())
            if (method in ('VanillaRatio06','AlwaysSuppress','HiddenCheapTree')) and not closed and step==think_limit and top not in [close_id,*CFG['source']['eos_ids']]:
                raw.fill_(-float('inf'))
                raw[close_id]=0
                events.append(dict(step=step,original_top=top,forced_close=True))
            elif probe_k:
                token,row,_=choose(raw,streams['probe'],probe=True,top_logprobs=probe_k)
                rows.append([(k,v.logprob) for k,v in row.items()])
                raw.fill_(-float('inf'));raw[token]=0
            elif method=='CGRS' and gate is not None:
                if streams['gate'].uniform()<gate: raw[list(IDS)]=-float('inf')
            elif learned and top in SR and not closed:
                from treecore.greedy_stage1 import argmax_action,raw_features,precommit_features
                decision=argmax_action(raw,SR)
                diag=raw_features(raw,SR,decision)
                diag['candidate_raw_logit']=decision['candidate_raw_logit']
                features=precommit_features(step,CFG['formal_main_budget'],top,history,False,diag)
                p=self.tree_actor.predict(hidden[0].float().cpu().numpy(),features,diag,families[str(top)])
                if p>.5:raw[SR]=-float('inf')
                events.append(dict(step=step,candidate=top,p_S=p,suppress=p>.5))
                history[0].append(step);history[1].append(top)
            elif method=='AlwaysSuppress' and top in trigger_ids and not closed:
                raw[trigger_ids]=-float('inf')
                events.append(dict(step=step,candidate=top,suppress=True))
            token=int(raw.argmax());tokens.append(token);closed=closed or token==close_id
            return scores
        self.amc_active=(original,tokens,events,rows,streams)
        model.compute_logits=hooked
    def amc_end(self):
        original,tokens,events,rows,streams=self.amc_active
        self.get_model().compute_logits=original
        del self.amc_active
        return dict(tokens=tokens,events=events,rows=rows,snapshots={k:rpc_snapshot(v) for k,v in streams.items()})
