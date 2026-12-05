"""Actual Transformers4.57.6 DynamicCache backend, supplied models only.

Current admission supports only the explicitly authorized random CPU tiny Qwen2.
There is no from_pretrained, download, CUDA initialization or model loading here.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import itertools
import torch
from transformers import DynamicCache,Qwen2ForCausalLM
from ..v2.backend import Call,Prediction
from .boundary import common_prefix


class CallerError(ValueError): pass
class AdmissionError(PermissionError): pass


def validate_tiny_config(config):
    if (config.model_type!='qwen2' or config.hidden_size>32 or config.num_hidden_layers>2
        or config.max_position_embeddings>512 or config.hidden_size<1):
        raise AdmissionError('only random CPU tiny Qwen2 <=32 hidden/2layers/512context admitted')
    # Refuse unsafe construction estimates before allocating real weights.
    upper=2*config.vocab_size*config.hidden_size + config.num_hidden_layers*(12*config.hidden_size**2+3*config.hidden_size*config.intermediate_size)
    if upper>12000000: raise AdmissionError('tiny estimated parameter bound exceeds12M')


class TensorScores(Mapping):
    def __init__(self,tensor): self.tensor=tensor
    def __len__(self): return self.tensor.numel()
    def __iter__(self): return iter(range(len(self)))
    def __getitem__(self,i):
        if type(i) is not int or not 0<=i<len(self): raise KeyError(i)
        return float(self.tensor[i])


@dataclass(eq=False)
class CacheHandle:
    physical: DynamicCache | None
    tokens: tuple
    owner: int
    version: int=0
    released: bool=False


@dataclass(frozen=True)
class HFCall(Call):
    version: int=-1


@dataclass
class HFPrediction(Prediction):
    raw_logits: object=None
    hidden: object=None
    observation: object=None


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class HFBackend:
    kind='SYNTHETIC_TINY_MODEL'
    _owners=itertools.count(1)

    def __init__(self,model,codec,*,test_logit_hook=None,diagnostic_permit=None):
        if not isinstance(model,Qwen2ForCausalLM): raise AdmissionError('Qwen2 causal model required')
        is_tiny=getattr(model,'_etcrc_random_tiny_authorized',False)
        if is_tiny:
            validate_tiny_config(model.config)
            if sum(p.numel() for p in model.parameters())>12000000: raise AdmissionError('actual parameters exceed12M')
            if any(p.device.type!='cpu' or p.dtype!=torch.float32 for p in model.parameters()): raise AdmissionError('CPU float32 required')
            self.context_limit=model.config.max_position_embeddings
        else:
            from .diagnostic import DiagnosticPermit
            if not isinstance(diagnostic_permit,DiagnosticPermit): raise AdmissionError('7B/HF large model remains HOLD without scoped authorization')
            diagnostic_permit.validate_model(model)
            if test_logit_hook is not None:raise AdmissionError('test logit hook forbidden for real diagnostics')
            self.kind='AUTHORIZED_FIXED_7B_DIAGNOSTIC';self.context_limit=328
        self.permit=diagnostic_permit
        self.device=next(model.parameters()).device
        if model.training or any(p.requires_grad for p in model.parameters()): raise AdmissionError('tiny must be eval/frozen')
        if model.config._attn_implementation!='eager': raise AdmissionError('eager attention required')
        self.model=model;self.codec=codec;self.test_logit_hook=test_logit_hook;self.owner=next(self._owners)
        self.observations=[];self.counts={'main':0,'probe':0};self._active=None;self._hidden=None
        self.observation_sink=None
        def before(module,args,kwargs):
            if self._active is None: return
            call=self._active
            ids=kwargs['input_ids'];positions=kwargs['cache_position']
            obs=dict(stream=call.stream,input_shape=list(ids.shape),input_token_ids=ids[0].tolist(),
                cache_position=positions.tolist(),position_ids=kwargs['position_ids'][0].tolist(),
                attention_length=kwargs['attention_mask'].shape[-1],cache_length_before=kwargs['past_key_values'].get_seq_length(),
                logits_to_keep=kwargs.get('logits_to_keep',0),
                planned_input_tokens=call.input_tokens,prefill=call.prefill,replay=call.replay,incremental=call.incremental,
                reuse_prefix_tokens=call.reuse_prefix_tokens,model_success=False)
            self.observations.append(obs)
            if self.observation_sink:self.observation_sink(dict(phase='enter',**obs))
        def after(module,args,kwargs,output):
            if self._active is not None and output is not None:
                obs=self.observations[-1];obs['model_success']=True
                obs['cache_length_after']=output.past_key_values.get_seq_length()
                obs['actual_logit_shape']=list(output.logits.shape)
                obs['layer_lengths']=[int(layer.keys.shape[-2]) for layer in output.past_key_values.layers]
                if self.observation_sink:self.observation_sink(dict(phase='exit',**obs))
        def norm(module,args,output):
            if self._active is not None: self._hidden=output[0,-1].detach().clone()
        self._hooks=[model.register_forward_pre_hook(before,with_kwargs=True),
            model.register_forward_hook(after,with_kwargs=True,always_call=True),model.model.norm.register_forward_hook(norm)]

    def _check(self,handle):
        if handle is None: return
        if not isinstance(handle,CacheHandle) or handle.owner!=self.owner or handle.released or handle.physical is None:
            raise CallerError('wrong owner/released cache handle')
        if handle.physical.get_seq_length()!=len(handle.tokens): raise CallerError('cache token/physical length mismatch')
        if any(layer.get_seq_length()!=len(handle.tokens) for layer in handle.physical.layers): raise CallerError('layer cache lengths differ')
        if len(handle.physical.layers)!=self.model.config.num_hidden_layers:raise CallerError('cache layer count differs')
        if any(layer.values is None or layer.values.shape!=layer.keys.shape for layer in handle.physical.layers):raise CallerError('K/V shapes differ')

    def plan(self,prefix,cache,stream):
        self._check(cache);prefix=tuple(prefix)
        if stream not in self.counts or not prefix: raise CallerError('stream/empty prefix')
        if len(prefix)>self.context_limit: raise CallerError('context exceeds admitted bound')
        if any(type(i) is not int or not 0<=i<self.model.config.vocab_size for i in prefix): raise CallerError('ID outside true model vocabulary')
        old=() if cache is None else cache.tokens
        version=-1 if cache is None else cache.version
        if not old: return HFCall(prefix,cache,stream,len(prefix),prefill=len(prefix),version=version)
        if len(prefix)>len(old) and prefix[:len(old)]==old:
            n=len(prefix)-len(old)
            return HFCall(prefix,cache,stream,n,reuse_prefix_tokens=len(old),version=version,
                **({'incremental':n} if n==1 else {'prefill':n}))
        reuse=min(common_prefix(old,prefix),len(prefix)-1)
        n=len(prefix)-reuse
        return HFCall(prefix,cache,stream,n,replay=n,reuse_prefix_tokens=reuse,version=version)

    def predict(self,call):
        if not isinstance(call,HFCall): raise CallerError('only backend-generated HFCall accepted')
        self._check(call.cache)
        current=-1 if call.cache is None else call.cache.version
        if current!=call.version: raise CallerError('stale plan; cache changed after planning')
        expected=self.plan(call.prefix,call.cache,call.stream)
        fields=['prefix','stream','input_tokens','prefill','replay','incremental','reuse_prefix_tokens','version']
        if any(getattr(call,n)!=getattr(expected,n) for n in fields): raise CallerError('caller modified call plan')
        if self.permit is not None:self.permit.before_forward(call)
        handle=call.cache or CacheHandle(DynamicCache(config=self.model.config),(),self.owner)
        handle.physical.crop(call.reuse_prefix_tokens)
        ids=torch.tensor([call.prefix[call.reuse_prefix_tokens:]],dtype=torch.long,device=self.device)
        positions=torch.arange(call.reuse_prefix_tokens,len(call.prefix),dtype=torch.long,device=self.device)
        if ids.numel()!=call.input_tokens: raise CallerError('actual input shape differs from plan')
        self._active=call
        try:
            with torch.inference_mode():
                out=self.model(input_ids=ids,attention_mask=torch.ones((1,len(call.prefix)),dtype=torch.long,device=self.device),
                    past_key_values=handle.physical,cache_position=positions,position_ids=positions.unsqueeze(0),
                    use_cache=True,return_dict=True,logits_to_keep=0)
            handle.physical=out.past_key_values;handle.tokens=call.prefix;handle.version+=1
            raw=out.logits[0,-1].detach().clone(); hidden=self._hidden
            obs=self.observations[-1]
            if obs['input_shape']!=[1,call.input_tokens] or obs['layer_lengths']!=[len(call.prefix)]*self.model.config.num_hidden_layers:
                raise CallerError('actual forward/cache shape invariant failed')
            index=self.counts[call.stream];self.counts[call.stream]+=1
            logits=TensorScores(raw)
            if self.test_logit_hook is not None:
                logits=dict(self.test_logit_hook(call.prefix,call.stream,raw,index))
                if any(type(i) is not int or not 0<=i<raw.numel() for i in logits): raise CallerError('test hook ID outside vocabulary')
            return HFPrediction(logits,handle,raw,hidden,obs)
        except BaseException:
            # A failed forward may have partially mutated physical KV: invalidate.
            handle.released=True;handle.physical=None
            raise
        finally: self._active=None

    def fork(self,handle):
        self._check(handle)
        if handle is None: return None
        data=[(layer.keys.detach().clone(),layer.values.detach().clone()) for layer in handle.physical.layers]
        return CacheHandle(DynamicCache(ddp_cache_data=data,config=self.model.config),handle.tokens,self.owner,handle.version)

    def fingerprint(self,handle):
        if handle is None: return None
        self._check(handle)
        return (handle.tokens,tuple((tuple(layer.keys.shape),str(layer.keys.dtype),tensor_sha(layer.keys),tensor_sha(layer.values))
            for layer in handle.physical.layers))

    def storages(self,handle):
        self._check(handle)
        return tuple((layer.keys.untyped_storage().data_ptr(),layer.values.untyped_storage().data_ptr()) for layer in handle.physical.layers)

    def release(self,handle):
        if handle is None: return
        if isinstance(handle,CacheHandle) and handle.owner==self.owner and handle.released: return
        self._check(handle);handle.physical=None;handle.released=True

    def close(self):
        for hook in self._hooks: hook.remove()
        self._hooks=[]
