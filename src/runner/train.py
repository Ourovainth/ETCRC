"""Optimize exact expected utility over the stored K3 leaves."""
from pathlib import Path
from runner.profiles import protocol
import hashlib
import json
import numpy as np
import torch
from .cli import ROOT, load, panel, write, locked
from .policy import fit_preprocessing, path_probabilities
from treecore.tree_pilot_analysis import ViewTree
from treecore.value_dataset import file_sha


def train(runtime):
    cfg=protocol(runtime)
    tc=cfg['training'];root=ROOT/runtime['output_dir'];collection=root/'collect'
    manifest = load(collection/'manifest.json')
    if manifest['protocol'] != cfg or manifest['model_revision'] != runtime['revision']:
        raise ValueError('Training trees belong to a different model or protocol')
    out=root/'training';out.mkdir(parents=True,exist_ok=True)
    rows=panel('collect',ROOT/runtime['data_dir'])
    hidden=[];groups=[];paths=[];actions=[];masks=[];gains=[]
    receipts=[]
    for i,q in enumerate(rows):
        if q['partition']!='train':continue
        folder=collection/f'{i:04}';folder=folder/load(folder/'result.json')['attempt']
        proof=load(folder/'COMPLETE.json')
        if proof['view_sha256']!=file_sha(folder/'view.json'):raise ValueError('Tree checksum mismatch')
        receipts.append(proof['view_sha256'])
        tree=ViewTree(load(folder/'view.json'))
        assert len(tree.questions)==1 and tree.questions[q['question_id']]['group_id']==q['group_id']
        indexes={}
        for node,f in sorted(tree.features.items()):
            assert f['partition']=='train' and f['group_id']==q['group_id']
            blob=collection/f['hidden']['file']
            if file_sha(blob)!=f['hidden']['sha256']:raise ValueError('Hidden checksum mismatch')
            indexes[node]=len(hidden);hidden.append(np.fromfile(blob,dtype='<f4'))
            groups.append(q['group_id'])
        for r in tree.roots:
            for leaf in tree.paths[r['root_id'],3]:
                seq=leaf['actual_actions'];node=r['node_id'];ix=[]
                for a in seq:
                    ix.append(indexes[node]);node=tree.edges[node,a]['destination_node_id']
                paths.append(ix+[0]*(3-len(ix)));actions.append([a=='S' for a in seq]+[False]*(3-len(ix)))
                masks.append([True]*len(ix)+[False]*(3-len(ix)))
                gains.append((leaf['R']-leaf['L_remaining']/20480)/len(tree.roots))
    if len(receipts)!=500:raise ValueError('Expected all 500 training trees')
    receipt=hashlib.sha256(json.dumps([receipts,tc]).encode()).hexdigest()
    with locked(out/'training.lock'):
        if (out/'models.json').exists():
            old=load(out/'models.json')
            if old['inputs']!=receipt:raise ValueError('Training inputs changed')
            for m in old['models']:
                if file_sha(out/m['file'])!=m['sha256']:raise ValueError('Changed checkpoint')
            if old['prep_sha256']!=file_sha(out/'prep.npz'):raise ValueError('Changed preprocessing')
            return
        h=np.asarray(hidden,dtype=np.float32)
        if h.shape[1]!=tc['hidden_dimension']:raise ValueError('Hidden width differs from selected model profile')
        x,prep=fit_preprocessing(h,groups)
        np.savez(out/'prep.npz',**prep)
        x=torch.from_numpy(x)
        plan=[torch.tensor(x) for x in (paths,actions,masks)]
        returns=torch.tensor(gains,dtype=torch.float32)/len(set(groups))
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True);models=[]
        for seed in tc['seeds']:
            torch.manual_seed(seed);net=torch.nn.Linear(x.shape[1],1)
            opt=torch.optim.AdamW(net.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
            for epoch in range(1,max(tc['epochs'])+1):
                opt.zero_grad()
                loss=-(path_probabilities(net(x).squeeze(-1),*plan)*returns).sum()
                if not torch.isfinite(loss):raise ValueError('Nonfinite tree loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),tc['clip']);opt.step()
                if epoch in tc['epochs']:
                    name=f's{seed}_e{epoch}';path=out/(name+'.pt')
                    torch.save(dict(weights=net.state_dict(), dimension=x.shape[1], method=tc['method'],
                                    model_revision=runtime['revision'], model_repo=cfg['model'],
                                    prep_sha256=file_sha(out/'prep.npz')),path)
                    models.append(dict(name=name,seed=seed,epoch=epoch,file=path.name,sha256=file_sha(path),
                        method='TreeObjective-NoH',feature_family='full_hidden',loss=float(loss.detach())))
        write(out/'models.json',dict(inputs=receipt,models=models,prep_sha256=file_sha(out/'prep.npz')))
