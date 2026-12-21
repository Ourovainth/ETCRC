"""Paper v0.2. One resident engine, independent question programs and request-scoped hooks."""
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from queue import Queue
from functools import lru_cache
from threading import Event
from time import perf_counter_ns
from pathlib import Path
import gc
import itertools
import json

from .paper_repeats import SEEDS, seed_for_repeat
from .paper_rng import ScientificStream
from .cli import ROOT, encode

METHODS = {"Vanilla","NoThinking","TALE-EP","DEER","CGRS","ETCRC","AlwaysSuppress","RandomSuppress-0.5","E5Suppress"}


@lru_cache(maxsize=1)
def prompt_settings():
    return json.loads((ROOT/"configs/prompt_baselines.json").read_text())


class Session:
    def __init__(self, owner, question, method, stage, repeat, checkpoint, submit):
        self.cfg, self.tok, self.q = owner.cfg, owner.tok, question
        self.cgrs_ids = owner.cgrs_ids
        self.model_key = owner.model_key
        self.method, self.stage, self.repeat = method, stage, repeat
        self.checkpoint, self.submit, self.requests = checkpoint, submit, []
        self.seed = owner.seed
        self.cursors, self.snapshots = {}, {}

    def generate(self, ids, limit, stop=(), probe=0, gate=None):
        ids = list(ids)
        if not 0 < limit <= self.cfg["context"]-len(ids):
            raise ValueError("Invalid request budget or context")
        is_estimate = self.method=="TALE-EP" and not self.requests
        role = "probe" if probe else "estimate" if is_estimate else "main"
        mode = ("probe" if probe else "gate" if gate is not None else "native" if is_estimate or
                self.method in ("NoThinking","DEER","CGRS") else self.method)
        stream = ("deer_probe" if self.method=="DEER" else "cgrs_probe") if probe else (
            "cgrs_gate" if mode=="gate" else "random_action" if mode=="RandomSuppress-0.5" else None)
        spec = dict(mode="RandomSuppress" if mode=="RandomSuppress-0.5" else mode,probe=probe,gate=gate,
                    cgrs_ids=self.cgrs_ids,checkpoint=self.checkpoint,ledger_role=role,
                    timing_vanilla=self.method=="Vanilla" and self.q.get("measure_latency",False))
        if mode=="E5Suppress":
            point=self.q["intervention"]
            spec.update(prefix_length=len(point["prefix_ids"]),expected_candidate=point["candidate"])
        if stream:
            identity=["etcrc-paper-v0.2",self.seed,self.model_key,self.method,self.stage,self.q.get("paper_dataset") or {"gpqa":"GPQA_D","amc":"AMC23","aime":"AIME24","aime25":"AIME25","math":"MATH500"}.get(self.q["dataset"],self.q["dataset"]),self.q["question_id"],stream]
            cursor=self.cursors.get(stream,0)
            spec.update(identity=identity,cursor=cursor)
            if not cursor:
                self.snapshots[stream]=ScientificStream(identity).snapshot()
        idx=len(self.requests)
        call_id=f"c{idx:04d}"
        begin=perf_counter_ns()
        answer,info=self.submit(ids,limit,list(stop),spec)
        end=perf_counter_ns()
        output=answer.outputs[0]
        tokens=list(output.token_ids)
        if list(answer.prompt_token_ids)!=ids or not 0<len(tokens)<=limit:
            raise ValueError("Unaligned or empty vLLM response")
        observed=info["tokens"]
        if len(observed)<len(tokens) or any(a is not None and a!=b for a,b in zip(observed,tokens)) or (len(observed)>len(tokens) and output.stop_reason not in stop):
            raise ValueError(f"Committed IDs disagree with head trace in {call_id}")
        main_offset=sum(len(c["ids"]) for c in self.requests if c["role"]=="main")
        events=[dict(e,main_step=main_offset+e["step"] if role=="main" else None) for e in info["events"] if e["step"]<len(tokens)]
        rows=info["rows"][:len(tokens)]
        if probe and len(rows)!=len(tokens):
            raise ValueError("Missing aligned probe logprobs")
        if stream:
            draws=sum(e.get("draw_index") is not None for e in events)
            self.cursors[stream]=cursor+draws
            self.snapshots[stream]["draws"]=cursor+draws
        self.requests.append(dict(call_id=call_id,parent_call_id=f"c{idx-1:04d}" if idx else None,
            role=role,main_offset=main_offset,probe=probe,gate=gate,temperature=1. if probe else 0.,top_p=1.,logprobs=probe or None,
            stop=list(stop),stop_reason=output.stop_reason,finish=output.finish_reason,limit=limit,prompt_ids=ids,
            ids=tokens,output_ids=tokens,input_length=len(ids),uncommitted_head_tokens=observed[len(tokens):],
            events=events,probe_logprobs=rows,
            probe_decoded_rows=[[dict(token_id=int(i),logprob=v,decoded_token=self.tok.decode([i],skip_special_tokens=False,
                clean_up_tokenization_spaces=False)) for i,v in row] for row in rows],rng_stream=stream,cursor_start=spec.get("cursor"),cursor_end=self.cursors.get(stream),
            started_ns=begin,finished_ns=end,num_cached_tokens=getattr(answer,"num_cached_tokens",None)))
        return output,tokens,dict(rows=rows,events=events)


class Online:
    def __init__(self,runtime,model_key,cfg=None,*,concurrency=8,seed=SEEDS[0]):
        from .profiles import paper_config
        from vllm import LLM
        self.cfg=cfg if cfg is not None else paper_config(runtime,model_key)
        if self.cfg["think_ratio"]!=.6:
            raise ValueError("Online requires eval_ratio06_b16384")
        self.seed,self.model_key,self.concurrency=seed,model_key,concurrency
        self.counter=itertools.count()
        if concurrency<1 or runtime.get("tensor_parallel_size",1)!=1:
            raise ValueError("Online head currently verified only for TP=1")
        self.engine=LLM(model=runtime["model_path"],dtype="bfloat16",max_model_len=self.cfg["context"],
            tensor_parallel_size=1,max_num_seqs=concurrency,max_num_batched_tokens=2048,enable_chunked_prefill=True,
            enable_prefix_caching=True,enforce_eager=True,gpu_memory_utilization=runtime["gpu_memory_utilization"],
            kv_cache_memory_bytes=runtime.get("kv_cache_memory_bytes"),
            seed=seed,generation_config="vllm",worker_extension_cls="runner.paper_worker.PaperWorker")
        self.tok=self.engine.get_tokenizer()
        audits=json.loads((ROOT/"configs/paper/references/tokenizer_audit_2026-12-11.json").read_text())
        audit=next(a for a in audits if a["model"]==self.cfg["model"] and a["revision"]==runtime["revision"])
        mapping=audit["cgrs_public_id_decodes"]
        self.cgrs_ids=[int(i) for i in mapping]
        if len(mapping)!=14 or any(self.tok.decode([int(i)],skip_special_tokens=False,clean_up_tokenization_spaces=False)!=s for i,s in mapping.items()):
            self.close()
            raise ValueError("CGRS 14-ID tokenizer audit mismatch")
        self.engine.collective_rpc("install_paper",args=(self.cfg,))
        from .paper_prefill import accept
        try:
            self.prefill=accept(self.engine,self.tok,runtime,model_key,'online',concurrency,
                                Path(runtime.get('workspace',ROOT))/'logs'/'paper'/'prefill')
        except BaseException:
            self.close()
            raise

    def prepare_timing(self,method,checkpoint):
        if method=="ETCRC":
            results=self.engine.collective_rpc("preload_paper_actor",args=(str(Path(checkpoint).resolve()),))
            if not results or not all(results):raise RuntimeError("ETCRC actor preload failed")
        details={}
        if method in ("DEER","CGRS"):
            from .paper import prepare_author
            details=prepare_author(self.model_key,method)
        elif method in ("TALE-EP","NoThinking"):
            prompt_settings()
        return dict(method=method,actor_preloaded=method=="ETCRC",**details)

    def reset_prefix_cache(self):
        return self.engine.llm_engine.reset_prefix_cache()

    def close(self):
        if getattr(self,"engine",None) is not None:
            core=self.engine.llm_engine.engine_core
            if hasattr(core,"shutdown"):
                core.shutdown()
            self.engine=None
            gc.collect()

    def __enter__(self): return self
    def __exit__(self,*_): self.close()

    def _question(self, q, method, stage, repeat, checkpoint, submit, start):
        from .paper import paper_author
        from .prompt_baselines import generate_prompt_baseline
        session=Session(self,q,method,stage,repeat,checkpoint,submit)
        q=dict(q,prompt=list(encode(self.tok,self.cfg,q["question"])))
        if method=="E5Suppress":
            point=q["intervention"]
            prefix=point["prefix_ids"]
            budget=self.cfg["formal_main_budget"]
            if (stage!="E5" or q["prompt"]!=point["prompt_ids"] or len(prefix)!=point["step"]
                    or not 0<=len(prefix)<int(budget*self.cfg["think_ratio"])):
                raise ValueError("E5 requires the exact Vanilla prompt and a pre-boundary prefix")
            # A single prefill recovers the precommit hidden state and logits. The
            # first sampled token is S itself. No A/trunk or score-only decode.
            _,ids,info=session.generate(q["prompt"]+prefix,budget-len(prefix))
            first=info["events"][0] if info["events"] else {}
            if (first.get("step")!=0 or first.get("candidate")!=point["candidate"] or
                    first.get("actual_action")!="S" or first.get("alternative_id")!=ids[0]):
                raise ValueError("E5 candidate or suppression mismatch")
            eos=ids[-1] in self.cfg["source"]["eos_ids"]
            if not eos and len(ids)+len(prefix)!=budget:
                raise RuntimeError("Unexplained E5 termination")
            # Decode the full answer for grading. Charge only newly generated tokens.
            r=dict(text=self.tok.decode(prefix+ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                   G_main=len(ids),termination="EOS" if eos else "MAX_NEW_TOKENS",
                   checkpoint_key=point["checkpoint_key"],prefix_length=len(prefix),
                   p_S=first["p_S"],candidate=first["candidate"],alternative_id=ids[0])
        elif method in ("TALE-EP","NoThinking"):
            code="TALE" if method=="TALE-EP" else method
            settings=prompt_settings()[code]
            r=generate_prompt_baseline(session,self.tok,self.cfg,code,q,settings)
        elif method in ("CGRS","DEER"):
            r=paper_author(session,self.model_key,method,q,"in-memory")
        else:
            _,ids,_=session.generate(q["prompt"],self.cfg["formal_main_budget"])
            eos=ids[-1] in self.cfg["source"]["eos_ids"]
            if not eos and len(ids)!=self.cfg["formal_main_budget"]:
                raise RuntimeError("Unexplained main termination")
            r=dict(text=self.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                   G_main=len(ids),termination="EOS" if eos else "MAX_NEW_TOKENS")
        calls=session.requests
        events=[dict(e,call_id=c["call_id"]) for c in calls for e in c["events"]]
        main=[i for c in calls if c["role"]=="main" for i in c["ids"]]
        if len(main)!=r["G_main"] or len(main)>self.cfg["formal_main_budget"]:
            raise RuntimeError("Main token ledger mismatch")
        visible=self.tok.decode(self.tok.encode(r["text"],add_special_tokens=False),skip_special_tokens=True,clean_up_tokenization_spaces=False)
        end=perf_counter_ns()
        return dict(dict(G_probe=0,G_estimate=0),**r) | dict(question_id=q["question_id"],qid=q["question_id"],
            dataset=q["dataset"],method=method,repeat=repeat,stage=stage,prompt_ids=q["prompt"],output_ids=main,
            calls=calls,events=events,visible=visible,engine_instance=getattr(self,'prefill',{}).get('engine_instance'),forced_close=any(e.get("forced_close") for e in events),
            rng=session.snapshots,started_ns=start,finished_ns=end,seconds=(end-start)/1e9,
            prefill_requests=len(calls),prompt_tokens=sum(c["input_length"] for c in calls),
            cached_prompt_tokens=(sum(c["num_cached_tokens"] for c in calls) if all(isinstance(c["num_cached_tokens"],int) for c in calls) else None),
            committed_decode_tokens=sum(len(c["ids"]) for c in calls),uncommitted_head_steps=sum(len(c["uncommitted_head_tokens"]) for c in calls))

    def run(self,method,questions,*,stage,repeat,checkpoint=None,concurrency=None,call_observer=None):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        repeat=int(str(repeat).removeprefix("r"))
        if self.seed!=seed_for_repeat(repeat):
            raise ValueError("Engine seed does not match the requested repeat")
        size=concurrency if concurrency is not None else self.concurrency
        if not 1<=size<=self.concurrency or method not in METHODS:
            raise ValueError("Invalid execution profile")
        if (stage=="E5")!=(method=="E5Suppress"):
            raise ValueError("Single interventions are restricted to E5")
        if method in ("ETCRC","E5Suppress"):
            if checkpoint is None or not Path(checkpoint).is_file():
                raise ValueError("ETCRC requires an explicitly frozen checkpoint")
            checkpoint=str(Path(checkpoint).resolve())
        todo=iter(questions)
        inbox,aborted=Queue(),Event()
        active,pending={},{}
        max_active=0
        seen=set()
        pool=ThreadPoolExecutor(max_workers=size,thread_name_prefix="paper-question")

        def fill():
            nonlocal max_active
            q=next(todo,None)
            if q is None: return
            key=(q["dataset"],q["question_id"])
            if key in seen: raise ValueError(f"Duplicate question {key}")
            seen.add(key)
            def submit(ids,limit,stops,spec):
                future=Future()
                inbox.put(("call",key,(ids,limit,stops,spec,future)))
                while not aborted.is_set():
                    try: return future.result(timeout=.2)
                    except TimeoutError:
                        if future.done(): raise
                raise RuntimeError("Question block aborted")
            active[key]=pool.submit(self._question,q,method,stage,repeat,checkpoint,submit,perf_counter_ns())
            active[key].add_done_callback(lambda f:inbox.put(("done",key,f)))
            max_active=max(max_active,len(active))

        try:
            for _ in range(size): fill()
            while active:
                # Each question emits exactly one next request or termination after a
                # response. Admit all ready programs before dispatching another step.
                while len(pending)<len(active):
                    kind,key,payload=inbox.get()
                    if kind=="done":
                        active.pop(key)
                        row=payload.result()
                        fill()
                        row["max_active"]=max_active
                        yield row
                        continue
                    ids,limit,stops,spec,future=payload
                    rid=f"paper-{next(self.counter)}"
                    spec["call_key"]=rid
                    sp=SamplingParams(temperature=0.,top_p=1.,max_tokens=limit,stop=stops or None,
                        stop_token_ids=self.cfg["source"]["eos_ids"],skip_special_tokens=False,spaces_between_special_tokens=False,
                        extra_args={"paper":spec},output_kind=RequestOutputKind.FINAL_ONLY)
                    if call_observer:
                        call_observer("start",key[1],rid,spec["ledger_role"])
                    self.engine.llm_engine.add_request(rid,dict(prompt_token_ids=ids),sp)
                    pending[rid]=(future,spec["mode"],key[1],spec.get("ledger_role","main"))
                if not pending: continue
                for answer in self.engine.llm_engine.step():
                    if not answer.finished: continue
                    rid=answer.request_id
                    future,mode,qid,role=pending.pop(rid)
                    if call_observer:
                        call_observer("end",qid,rid,role,len(answer.outputs[0].token_ids))
                    trace=(dict(tokens=list(answer.outputs[0].token_ids),events=[],rows=[]) if mode=="native"
                           else self.engine.collective_rpc("take_paper_trace",args=(rid,))[0])
                    future.set_result((answer,trace))
        finally:
            aborted.set()
            if pending:
                self.engine.llm_engine.abort_request(list(pending))
            pool.shutdown(wait=True,cancel_futures=True)
