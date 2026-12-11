"""Durable operational-cost journal. Scientific answer costs are sealed separately."""
import json
import os
from pathlib import Path
import time
import uuid
from .paper_store import canonical,put,read

ROLES=('main','probe','estimate')


class Attempt:
    def __init__(self,folder,execution):
        self.where=Path(folder)/'attempt_runs'/uuid.uuid4().hex
        self.where.mkdir(parents=True)
        self.start=time.perf_counter()
        put(self.where/'start.json',dict(attempt_id=self.where.name,execution=execution or {'source':'local_fixture'},
                                         start_ns=time.time_ns()))
        self.journal=self.where/'events.jsonl'
    def event(self,kind,qid,**fields):
        data=canonical(dict(kind=kind,question_id=qid,utc_ns=time.time_ns(),**fields))+b'\n'
        with self.journal.open('ab') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
    def call(self,kind,qid,request,role,tokens=None):
        if kind not in ('start','end') or role not in ROLES or (kind=='end' and (type(tokens)!=int or tokens<0)):
            raise ValueError('Invalid operational call receipt')
        self.event(kind,qid,request=request,role=role,tokens=tokens)
    def finish(self,status):
        put(self.where/'end.json',dict(elapsed_seconds=time.perf_counter()-self.start,status=status))
    @staticmethod
    def rows(folder):
        for begin in sorted((Path(folder)/'attempt_runs').glob('*/start.json')):
            meta=read(begin);d=begin.parent;received=[];started={};counts=dict.fromkeys(ROLES,0)
            closed=set();last=meta['start_ns'];tail_missing=False
            journal=d/'events.jsonl'
            raw=journal.read_bytes() if journal.exists() else b''
            for line in raw.splitlines(keepends=True):
                if not line.endswith(b'\n'):
                    tail_missing=True;break  # abrupt power loss, never invent a token count
                e=json.loads(line);last=max(last,e['utc_ns']);k=e['kind']
                if k=='answer':
                    received.append(e['question_id']);continue
                rid=e['request'];pair=(e['question_id'],e['role'])
                if k=='start' and rid not in started:
                    started[rid]=pair
                elif k=='end' and started.get(rid)==pair and rid not in closed:
                    counts[e['role']]+=e['tokens'];closed.add(rid)
                else:raise ValueError('Mismatched call in operational ledger')
            end=d/'end.json'
            result=read(end) if end.exists() else dict(status='interrupted',elapsed_seconds=(last-meta['start_ns'])/1e9)
            yield dict(meta,**result,generated_question_ids=received,generated_token_counts=counts,
                       started_calls=len(started),finished_calls=len(closed),unresolved_calls=len(started)-len(closed),
                       exact_finished_call_tokens=not tail_missing and len(started)==len(closed),
                       elapsed_is_lower_bound=not end.exists(),journal_tail_missing=tail_missing)
