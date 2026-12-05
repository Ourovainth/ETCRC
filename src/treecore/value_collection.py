import hashlib

class PredictionTap:
    """Observe last normalized prefix vector and the actual LM-head input/output.

    Hooks return None and do not change model outputs. Only last-position
    vectors/logits are retained, never every layer's full hidden-state sequence.
    """
    def __init__(self, model):
        self.norm = model.model.norm
        self.head = model.lm_head
        self.handles = []
        self.norm_h = self.head_h = self.head_logits = None

    def __enter__(self):
        def norm_hook(module, inputs, output):
            self.norm_h = output[0, -1].detach().clone()
        def head_before(module, inputs):
            self.head_h = inputs[0][0, -1].detach().clone()
        def head_after(module, inputs, output):
            self.head_logits = output[0, -1].detach().clone()
        self.handles = [self.norm.register_forward_hook(norm_hook),
                        self.head.register_forward_pre_hook(head_before),
                        self.head.register_forward_hook(head_after)]
        return self

    def __exit__(self, *exc):
        for handle in self.handles: handle.remove()

def tensor_blob(folder, name, tensor):
    raw = tensor.detach().float().cpu().numpy().astype('<f4').tobytes()
    path = folder/name
    path.write_bytes(raw)
    return {'file': name, 'dtype': '<f4', 'shape': list(tensor.shape), 'sha256': hashlib.sha256(raw).hexdigest()}
