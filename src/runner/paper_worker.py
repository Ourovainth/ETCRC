"""vLLM V1 eager head extension with independently scoped scientific streams."""
from collections import defaultdict
import math
import torch
from .paper_rng import ScientificStream


def probe_sample(raw, stream, width):
    values = raw.float()
    logps = values.log_softmax(0)
    probs = values.softmax(0)
    cdf = probs.cumsum(0)
    u = stream.uniform()
    token = int(torch.searchsorted(cdf, cdf.new_tensor(u), right=True))
    if token == len(values):
        token = int((probs > 0).nonzero()[-1].item())
    # vLLM returns sampled token first, then top logits, retaining insertion order.
    ids = list(dict.fromkeys([token, *torch.argsort(values, descending=True, stable=True)[:width].tolist()]))
    return token, list(zip(ids, logps[ids].tolist())), u


def _context(steps, gaps, recent, family):
    from .etcrc import features
    def column(values):
        return torch.tensor(values, device=gaps.device)
    one_hot = column(family)[:, None] == torch.arange(4, device=gaps.device)[None, :]
    return features(column(steps), gaps, column(recent), one_hot)


def _dynamic_decisions(actor, hidden, cheap, scores, candidates, alternatives, steps, histories, family, replay):
    """All features precede the candidate. An unsupported S uses a zero gap and falls back to A."""
    ids = torch.tensor(candidates, device=scores.device)
    top = scores.gather(1, ids[:, None]).flatten().float()
    gaps = torch.where(alternatives.isfinite(), top - alternatives.float(), 0.)
    recent = [sum(step - prev <= 128 for prev, _ in history)
              for step, history in zip(steps, histories, strict=True)]
    context = _context(steps, gaps, recent, family)
    decisions = actor.decision_tensor(hidden, cheap, context)
    fields = [decisions, gaps[:, None]]
    if replay:
        fields.extend((top[:, None], alternatives.float()[:, None]))
    for i, (p, score, t, tau, gap, *logits) in enumerate(torch.cat(fields, 1).tolist()):
        trace = dict(raw_score=score, threshold_logit=t, threshold=tau, logit_gap=gap,
                     recent128=recent[i], family_id=family[i], decision_step=steps[i])
        if replay:
            trace.update(candidate_logit=logits[0], alternative_logit=logits[1])
        yield p, trace


class PaperWorker:
    def finish_paper_prefill(self):
        self.paper_accepting=False
        return not self.paper_prefills

    def take_paper_prefill(self,tag):
        return self.paper_prefills.pop(tag)

    def preload_paper_actor(self,path):
        from .policy import Actor
        device=next(self.get_model().parameters()).device
        actor=Actor(path).to(device)
        h = None if actor.family == 'Cheap' else torch.zeros((1, actor.mean.numel()), device=device)
        cheap = torch.zeros((1, 19), device=device) if 'Cheap' in actor.family else None
        context = _context([0], torch.zeros(1, device=device), [0], [0]) if actor.dynamic else None
        actor.predict_tensor(h, cheap, context).item()
        self.paper_actors[path]=actor
        return True

    def install_paper(self, cfg):
        self.paper_accepting=True
        self.paper_prefills = {}
        self.paper_cfg = cfg
        self.paper_traces = {}
        self.paper_actors = {}
        self.paper_trigger_lut = None
        self.paper_families = {v: ("wait","but","alternatively","hmm").index(k.strip().lower()) for k,v in cfg["sr18"].items()}
        head = self.get_model()
        original = head.compute_logits

        def compute(hidden, *args, **kwargs):
            logits = original(hidden, *args, **kwargs)
            runner = self.model_runner
            ids = runner.input_batch.req_ids
            if len(ids) != len(hidden) or len(hidden) != len(logits):
                raise RuntimeError("Unsupported vLLM multi-step/speculative layout")
            if self.paper_accepting:
                from .paper_prefill import capture
                if capture(self,head,hidden,logits):return logits
            source = cfg["source"]
            triggers = source["trigger_ids"]
            close = source["close_think_id"]
            ends = {*source["eos_ids"], close}
            modes = [runner.requests[rid].sampling_params.extra_args["paper"]["mode"] for rid in ids]
            from .paper_numerics import check_raw_logits
            check_raw_logits(logits)
            if all(mode=="native" for mode in modes):
                return logits
            candidates = logits.argmax(-1)
            compact = all(mode in ("Vanilla","ETCRC","RandomSuppress","AlwaysSuppress","TALE-EP","native") for mode in modes)
            if compact:
                # For ordinary greedy steps the frontend already owns the committed ID.
                # Only transfer row indices and candidates needed for membership/closure
                # decisions. Avoid copying the whole batch of IDs or Hidden to the host.
                if self.paper_trigger_lut is None:
                    self.paper_trigger_lut = torch.zeros(logits.shape[1],dtype=torch.bool,device=logits.device)
                    self.paper_trigger_lut[triggers]=True
                    self.paper_trigger_lut[close]=True
                watched = self.paper_trigger_lut[candidates]
                which = watched.nonzero().flatten()
                tops=[None]*len(ids)
                for i,top in torch.stack((which,candidates[which]),dim=1).tolist(): tops[i]=top
            else:
                tops = candidates.tolist()
            groups = defaultdict(list)
            for i, rid in enumerate(ids):
                req = runner.requests[rid]
                if runner.seq_lens.np[i] < req.num_tokens:
                    continue
                spec = req.sampling_params.extra_args["paper"]
                if spec["mode"]=="native":
                    continue
                key = spec["call_key"]
                s = self.paper_traces.get(key)
                if s is None:
                    s = self.paper_traces[key] = dict(tokens=[], events=[], rows=[], closed=False, history=[],
                        stream=ScientificStream(spec["identity"],spec["cursor"]) if "identity" in spec else None)
                step = len(s["tokens"])
                if req.num_tokens != len(req.prompt_token_ids) + step:
                    raise RuntimeError("Unaligned precommit head position")
                top, token = tops[i], tops[i]
                if top is None:
                    s["tokens"].append(None)
                    continue
                raw, mode = logits[i], spec["mode"]
                absolute_step = step
                if mode == "E5Suppress":
                    # The shared prefix is in the prompt. Keep the ORIGINAL
                    # thinking boundary and force S exactly once, even for p<=.5.
                    absolute_step += spec["prefix_length"]
                    if step == 0:
                        # Bind the intervention to the recorded E1 action pair. Re-prefill
                        # can change the greedy ranking, so log both fresh argmaxes first.
                        candidate, alt = spec["expected_candidate"], spec["source_alternative"]
                        if (type(candidate) is not int or candidate not in triggers or candidate in ends or
                                type(alt) is not int or not 0 <= alt < raw.numel() or alt in triggers or
                                not 0 <= absolute_step < int(cfg["formal_main_budget"] * cfg["think_ratio"])):
                            raise ValueError("Invalid E5 source decision")
                        s["replay_candidate"], s["source_alternative"] = top, alt
                        top = candidate
                        # The first request is exactly original prompt + Vanilla prefix.
                        # Only the latter contributes to the causal event history.
                        n = spec["prefix_length"]
                        if not 0 <= n <= len(req.prompt_token_ids):
                            raise ValueError("Invalid E5 prefix length")
                        prefix_ids = req.prompt_token_ids[len(req.prompt_token_ids)-n:]
                        s["history"] = [(j, t) for j, t in enumerate(prefix_ids) if t in triggers]
                    else:
                        mode = "Vanilla"
                event = None
                if mode == "probe":
                    token,row,u = probe_sample(raw,s["stream"],spec["probe"])
                    s["rows"].append(row)
                    event = dict(kind="probe_draw", step=step, u=u, draw_index=s["stream"].draws-1)
                elif mode == "gate":
                    u = s["stream"].uniform()
                    masked = u < spec["gate"]
                    if masked:
                        raw[spec["cgrs_ids"]] = -float("inf")
                        token = int(raw.argmax())
                    event = dict(kind="cgrs_gate", step=step, probability=spec["gate"], u=u,
                                 draw_index=s["stream"].draws-1, applied=masked, hit=masked and top in spec["cgrs_ids"])
                elif mode in ("Vanilla","TALE-EP","ETCRC","RandomSuppress","AlwaysSuppress","E5Suppress") and not s["closed"]:
                    # The request itself ends at the shared quota. An injected
                    # close is input to a separate answer, never a sampled ID.
                    if absolute_step >= int(cfg["formal_main_budget"] * cfg["think_ratio"]):
                        raise RuntimeError("Thinking request crossed its quota")
                    if mode != "TALE-EP" and top in triggers and top not in ends:
                        groups[(mode,spec.get("checkpoint"),mode=="Vanilla" and spec.get("timing_vanilla",False))].append((i,s,step,top,absolute_step))
                        continue
                if (token != top and mode != "gate") or mode == "probe":
                    raw.fill_(-float("inf"))
                    raw[token] = 0
                if event is not None:
                    s["events"].append(dict(event,candidate=top,committed_id=token))
                s["tokens"].append(token)
                s["closed"] |= token == close
            for (mode,path,skip_alternative), entries in groups.items():
                indices,states,steps,candidates,positions = map(list,zip(*entries))
                if skip_alternative:
                    # E6 times Vanilla's actual greedy path. No S action is requested.
                    support,alts=[False]*len(indices),[None]*len(indices)
                else:
                    scores = logits[indices]
                    alternatives = scores.clone()
                    alternatives[:,triggers] = -float("inf")
                    vals, alts = alternatives.max(1)
                    support, alts = vals.isfinite().tolist(), alts.tolist()
                if mode=="E5Suppress":
                    # Score the two original IDs on the unmodified logits. The frozen
                    # controller applies its usual nonnegative gap transform.
                    for state, fresh in zip(states, alts, strict=True):
                        state["replay_alternative"] = fresh
                    alts = [state["source_alternative"] for state in states]
                    vals = scores.gather(1, torch.tensor(alts, device=scores.device)[:, None]).flatten()
                    if not torch.isfinite(vals).all() or not torch.isfinite(
                            scores.gather(1, torch.tensor(candidates, device=scores.device)[:, None])).all():
                        raise ValueError("Nonfinite E5 source logits")
                ps = [float(mode=="AlwaysSuppress") if mode!="RandomSuppress" else .5]*len(indices)
                audit = None
                if mode in ("ETCRC","E5Suppress"):
                    from .policy import Actor,cheap_tensor
                    if path not in self.paper_actors:
                        self.paper_actors[path] = Actor(path).to(hidden.device)
                    actor=self.paper_actors[path]
                    cheap=None
                    families=[self.paper_families[c] for c in candidates]
                    histories=[s["history"] for s in states]
                    if "Cheap" in actor.family:
                        cheap=cheap_tensor(scores, candidates, triggers, families, positions, histories,
                                           budget=cfg["formal_main_budget"])
                    if getattr(actor, "dynamic", False):
                        ps,audit=zip(*_dynamic_decisions(actor, hidden[indices], cheap, scores, candidates,
                                                        vals, positions, histories, families, mode=="E5Suppress"))
                    else:
                        ps=actor.predict_tensor(hidden[indices],cheap).reshape(-1).tolist()
                for j,(i,s,step,top,alt,valid,p) in enumerate(zip(indices,states,steps,candidates,alts,support,ps,strict=True)):
                    if not math.isfinite(p) or not 0<=p<=1:
                        raise ValueError("Invalid controller probability")
                    u=s["stream"].uniform() if mode=="RandomSuppress" else None
                    ask=u<.5 if u is not None else mode=="E5Suppress" or p>.5
                    if mode=="E5Suppress" and not valid:
                        raise ValueError("No legal S alternative at the paired prefix")
                    use=ask and valid
                    token=alt if use else top
                    if mode=="E5Suppress":
                        # Only the first continuation token is forced. The worker
                        # switches to Vanilla at the very next decoding step.
                        logits[i].fill_(-float("inf"))
                        logits[i,alt] = 0
                    elif use:
                        logits[i,triggers]=-float("inf")
                    s["tokens"].append(token)
                    s["closed"] |= token==close
                    s["events"].append(dict(kind="sr18",step=step,candidate=top,alternative_id=alt if valid else None,
                        alternative_measured=not skip_alternative,p_S=p,requested_action="S" if ask else "A",actual_action="S" if use else "A",
                        committed_id=token,fallback=ask and not valid,u=u,draw_index=s["stream"].draws-1 if u is not None else None))
                    if mode=="E5Suppress":
                        # Only audit replay needs the vector for CPU score verification.
                        s["events"][-1].update(precommit_hidden=hidden[i].detach().float().cpu().tolist(),
                            replay_candidate=s["replay_candidate"], replay_alternative=s["replay_alternative"])
                    if audit is not None:
                        s["events"][-1].update(audit[j])
                    s["history"].append((positions[j],top))
            return logits
        head.compute_logits=compute

    def take_paper_trace(self, call_key):
        state=self.paper_traces.pop(call_key)
        return {k:state[k] for k in ("tokens","events","rows")}
