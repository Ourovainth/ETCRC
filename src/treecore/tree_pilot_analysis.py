from collections import defaultdict

from .tree_pilot import DEN

class ViewTree:
    def __init__(self,data):
        self.budget=data['budget'];self.depth=data['depth'];self.questions={q['question_id']:q for q in data['questions']}
        self.roots=data['roots'];self.states=data['states'];self.carriers=data['carriers']
        self.edges={(e['source_node_id'],e['action']):e for e in data['edges']}
        self.features={f['node_id']:f for f in data['features']}
        self.q={(q['node_id'],q['h'],q['action'],q['criterion']):q for q in data['q_labels']}
        self.objects={'q_label':{str(i):q for i,q in enumerate(data['q_labels'])}}
        self.paths=defaultdict(list)
        for p in data['paths']:self.paths[p['root_id'],p['depth_limit']].append(p)

    def tokens(self,cid):return self.carriers[cid]['token_ids']

    def enumerate(self,node,h):
        if h==0:
            n=self.states[node];c=self.carriers[n['carrier_id']]
            return [{'actions':'','carrier_id':c['carrier_id'],'R':c['grade']['correct'],'L':len(c['token_ids'])-n['step']}]
        paths=[]
        for action in 'AS':
            e=self.edges[node,action]
            tails=self.enumerate(e['destination_node_id'],h-1) if e['destination_node_id'] else [
                {'actions':'','carrier_id':e['carrier_id'],'R':e['terminal_correct'],'L':0}]
            paths.extend({**t,'actions':action+t['actions'],'L':e['local_tokens']+t['L']} for t in tails)
        return paths

    def best(self,node,h,action=None):
        paths=self.enumerate(node,h)
        if action is not None:paths=[p for p in paths if p['actions'].startswith(action)]
        return min(paths,key=lambda p:(-(DEN*p['R']-p['L']),p['actions']))
