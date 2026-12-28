from collections import defaultdict

from .tree_pilot import DEN, checked_denominator

class ViewTree:
    def __init__(self,data):
        self.budget=data['budget'];self.depth=data['depth'];self.questions={q['question_id']:q for q in data['questions']}
        self.denominator=checked_denominator(data.get('utility_length_denominator',DEN))
        self.labels={'Q':data['q_labels'],'V':data['v_labels']}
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
        return min(paths,key=lambda p:(-(self.denominator*p['R']-p['L']),p['actions']))

    def verify_targets(self):
        """Re-enumerate all reachable Q/V targets, including the h=0 Allow tails."""
        reachable={(r['node_id'],h) for r in self.roots for h in range(1,self.depth+1)}
        pending=list(reachable)
        while pending:
            node,h=pending.pop()
            if not h:continue
            for action in 'AS':
                dest=self.edges[node,action]['destination_node_id']
                if dest is not None and (dest,h-1) not in reachable:
                    reachable.add((dest,h-1))
                    pending.append((dest,h-1))
        expected={'V':{(n,h,None) for n,h in reachable},
                  'Q':{(n,h,a) for n,h in reachable if h for a in 'AS'}}
        for prefix,rows in self.labels.items():
            for row in rows:
                key=(row['node_id'],row['h'],row.get('action'))
                if row['criterion']!='utility' or key not in expected[prefix]:
                    raise ValueError(f'Unexpected or duplicate {prefix} target at {key}')
                expected[prefix].remove(key)
                best=self.best(*key)
                # Both denominators exceed the token budget. A stale J can
                # therefore leave the best path and its R and L unchanged.
                target=(best['R'],best['L'],best['R']-best['L']/self.denominator,
                        best['carrier_id'],list(best['actions']))
                stored=(row[prefix+'_R'],row[prefix+'_L'],row[prefix+'_J'],
                        row['selected_carrier_id'],row['actual_actions'])
                if stored!=target:
                    raise ValueError(f'Changed {prefix} target at {key}')
            if expected[prefix]:
                raise ValueError(f'Missing {prefix} targets in tree archive')
        return sum(map(len,self.labels.values()))
