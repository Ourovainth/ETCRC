"""Small v3 helpers: bounded eager prefill estimate and in-path prefix audit."""
from pathlib import Path
import json
from .storage import atomic_json
from .cgrs_complete_v3 import Journal,JobStop


def memory_bound_MiB(allocated_MiB,input_tokens,prefix_tokens,*,layers=28,kv_heads=4,heads=28,head_dim=128,intermediate=18944):
    # Active KV is already included in allocated. Add growth, concat temporary,
    # simultaneous eager scores/fp32 softmax/cast, MLP and fixed workspace margin.
    growth=2*layers*kv_heads*head_dim*2*input_tokens
    concat=2*kv_heads*head_dim*2*prefix_tokens
    attention=heads*input_tokens*prefix_tokens*8
    activations=10*intermediate*input_tokens*2
    return allocated_MiB+(growth+concat+attention+activations)/2**20+512


class PrefixJournal(Journal):
    FIELDS={
      'rng_initial':['question','stream','engine','torch','seed','identity','draws','state_b64'],
      'request':['question','stream','request_id','prompt_ids','max_tokens','temperature','top_p','stop'],
      'forward_enter':['stream','request_id','input_ids','cache_position','position_ids','attention_length','cache_before','logits_to_keep'],
      'generated':['stream','request_id','generated_index','token_id','raw_top1','processed_top1','returned_logprobs'],
      'gate':['question','p','u','draw_index','mask','raw_top1','token_ids'],
      'probe_rng':['question','request_id','draw_index','u','sampled_token','CDF_low','CDF_high','sampled_logprob','roundoff_fallback'],
      'certainty':['value','returned_row_widths','normalization_width'],
      'logit_diagnostic':['question','stream','request_id','step','raw_dtype','raw_top5','target14','raw_top1','processed_top1','mask_applied']}

    def __init__(self,path,reference_events,reference_rng,outdir):
        super().__init__(path)
        self.expected={k:[e for e in reference_events if e['kind']==k] for k in self.FIELDS}
        self.positions={k:0 for k in self.FIELDS};self.target=sum(e['stream']=='main' for e in self.expected['generated'])
        if self.target!=256:raise ValueError('Expected original256 main prefix')
        self.reference_rng=reference_rng;self.outdir=Path(outdir);self.main_seen=0;self.active=True;self.get_rng=None

    def add(self,kind,**data):
        e=super().add(kind,**data)
        if not self.active or kind not in self.FIELDS:return e
        i=self.positions[kind];seq=self.expected[kind]
        expected=seq[i] if i<len(seq) else None
        keys=self.FIELDS[kind]
        differences={k:{'expected':None if expected is None else expected.get(k),'actual':data.get(k)}
                     for k in keys if expected is None or expected.get(k)!=data.get(k)}
        if differences:
            self.active=False
            failure=dict(comparison_kind=kind,kind_index=i,main_before=self.main_seen,differences=differences,
                note='within same new path; no retry/seed change; actual computation charged')
            atomic_json(self.outdir/'PREFIX_FIRST_DIVERGENCE.json',failure)
            super().add('prefix_first_divergence',**failure)
            raise JobStop('ENGINEERING_PREFIX_DIVERGENCE')
        self.positions[kind]+=1
        if kind=='generated' and data['stream']=='main':
            self.main_seen+=1
            if self.main_seen==self.target:
                rng=self.get_rng()
                if rng!=self.reference_rng:
                    self.active=False
                    atomic_json(self.outdir/'PREFIX_FIRST_DIVERGENCE.json',dict(kind='RNG_final',expected=self.reference_rng,actual=rng))
                    raise JobStop('ENGINEERING_PREFIX_DIVERGENCE')
                if any(self.positions[k]!=len(self.expected[k]) for k in self.FIELDS):
                    raise JobStop('ENGINEERING_PREFIX_EVENT_COUNT_DIVERGENCE')
                self.active=False
                proof=dict(PASS=True,main_tokens=256,events_by_kind=self.positions.copy(),RNG_final_equal=True,
                    no_additional_reference_generation=True,old_stop_cleanup_not_compared=True)
                atomic_json(self.outdir/'PREFIX_256_MATCH.json',proof)
                super().add('prefix_256_match',**proof)
        return e


def classify_path(backend,run,question_id,cost):
    reason=backend.stopped.get(question_id) or (run.get('failure') or {}).get('message')
    events=backend.journal.events
    if any(e['kind'] in ['certainty_failure','forward_failure','prefix_first_divergence'] for e in events):
        return reason if reason and reason.startswith('ENGINEERING_PREFIX') else 'FAILED'
    if reason=='EOS':return 'EOS'
    if cost['G_main']>=16384:return 'MAX_NEW_TOKENS'
    if reason and reason.startswith('ENGINEERING_'):return reason
    states=run.get('native_terminal_states') or []
    if len(states)!=1:return 'FAILED'
    state=states[0];message=state.get('error_message') or str(state.get('output') or '')
    if state.get('too_long')==1:return 'METHOD_TOO_LONG'
    if state['state']=='finished':return 'METHOD_ANSWER_LENGTH_LIMIT'
    if 'Skipped answer generation due to length limit' in message:return 'METHOD_ANSWER_LENGTH_LIMIT'
    if 'Exceeded model context window' in message or 'exceeds context window' in message:return 'METHOD_CONTEXT_LIMIT'
    return 'FAILED'
