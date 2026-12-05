import json

from pathlib import Path

from .prefix_tree import choose

VERSION = 'math30_common_roots_b8192_b16384_k3_k4_pilot_v1'

BUDGET = 16384

DEN = 20480

def read(p):
    return json.loads(Path(p).read_text())

def terminal(correct, length, carrier, actions=()):
    if correct not in (0,1) or not 0<=length<=BUDGET:
        raise ValueError('Invalid fixed-budget terminal target')
    return {'R':int(correct),'L':int(length),'J':correct-length/DEN,
            'utility_units':DEN*int(correct)-length,'carrier_id':carrier,'actions':list(actions)}

def finite(node,h,baseline,edge,memo=None):
    if h<0:raise ValueError('Negative decision depth')
    memo={} if memo is None else memo
    if (node,h) in memo:return memo[node,h]
    if h==0:out={'V':baseline(node),'Q':{},'best_action':None}
    else:
        qs={}
        for a in 'AS':
            e=edge(node,a)
            if e is None:raise ValueError('Cannot label an incomplete counterfactual tree')
            if e['destination_node_id'] is None:qs[a]=terminal(e['terminal_correct'],e['local_tokens'],e['carrier_id'],[a])
            else:
                tail=finite(e['destination_node_id'],h-1,baseline,edge,memo)['V']
                qs[a]=terminal(tail['R'],e['local_tokens']+tail['L'],tail['carrier_id'],[a]+tail['actions'])
        v=choose(list(qs.values()),'utility');out={'V':v,'Q':qs,'best_action':v['actions'][0]}
    memo[node,h]=out
    return out

