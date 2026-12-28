import json

from pathlib import Path

from .prefix_tree import choose

VERSION = 'math30_common_roots_b8192_b16384_k3_k4_pilot_v1'

BUDGET = 16384

# Unmarked archives and the historical run.py executor use the original scale.
DEN = 20480
PAPER_DEN = 40960

def checked_denominator(value):
    if type(value) is not int or value not in (DEN, PAPER_DEN):
        raise ValueError('Unknown tree utility denominator')
    return value

def read(p):
    return json.loads(Path(p).read_text())

def terminal(correct, length, carrier, actions=(), *, denominator=DEN):
    if correct not in (0,1) or not 0<=length<=BUDGET:
        raise ValueError('Invalid fixed-budget terminal target')
    checked_denominator(denominator)
    return {'R':int(correct),'L':int(length),'J':correct-length/denominator,
            'utility_units':denominator*int(correct)-length,'carrier_id':carrier,'actions':list(actions)}

def finite(node,h,baseline,edge,memo=None,*,denominator=DEN):
    if h<0:raise ValueError('Negative decision depth')
    memo={} if memo is None else memo
    if (node,h) in memo:return memo[node,h]
    if h==0:out={'V':baseline(node),'Q':{},'best_action':None}
    else:
        qs={}
        for a in 'AS':
            e=edge(node,a)
            if e is None:raise ValueError('Cannot label an incomplete counterfactual tree')
            if e['destination_node_id'] is None:
                qs[a]=terminal(e['terminal_correct'],e['local_tokens'],e['carrier_id'],[a],denominator=denominator)
            else:
                tail=finite(e['destination_node_id'],h-1,baseline,edge,memo,denominator=denominator)['V']
                qs[a]=terminal(tail['R'],e['local_tokens']+tail['L'],tail['carrier_id'],[a]+tail['actions'],
                               denominator=denominator)
        v=choose(list(qs.values()),'utility');out={'V':v,'Q':qs,'best_action':v['actions'][0]}
    memo[node,h]=out
    return out

