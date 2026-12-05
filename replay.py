"""Native Qwen replay adapted from MathematicalQualiaCanditate/cuda_workspace/run.py."""
import torch

def tensor_output(y):
    return y[0] if isinstance(y, (tuple, list)) else y

class Replay:
    """Capture native layer-call arguments and reuse them, including rotary positions."""
    def __init__(self, model, ids, start, end):
        self.model, self.start, self.end = model, start, end
        self.layers = model.model.layers
        self.calls = {}
        self.initial = None
        hooks = []
        def make_hook(i):
            def hook(module, args, kwargs):
                kw = dict(kwargs)
                if args:
                    hidden, tail = args[0], args[1:]
                else:
                    hidden, tail = kw.pop("hidden_states"), ()
                if i == start:
                    self.initial = hidden.detach().clone()
                for key in ("past_key_values", "past_key_value"):
                    if kw.get(key) is not None:
                        raise RuntimeError("Unexpected KV cache; recurrence requires use_cache=False.")
                self.calls[i] = (bool(args), tail, kw)
            return hook
        try:
            for i in range(start, len(self.layers)):
                hooks.append(self.layers[i].register_forward_pre_hook(make_hook(i), with_kwargs=True))
            self.native = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0,-1].float()
        finally:
            for h in hooks:
                h.remove()
        if self.initial is None or len(self.calls) != len(self.layers)-start:
            raise RuntimeError("Could not capture native Qwen decoder layer calls.")
        self.n = ids.shape[1]

    def layer(self, i, x, bidirectional=False):
        positional, tail, kw = self.calls[i]
        kw = dict(kw)
        if bidirectional:
            if "attention_mask" not in kw:
                raise RuntimeError("Cannot safely override the captured attention mask.")
            # No padding, one sequence. Preserve native RoPE and positions.
            kw["attention_mask"] = torch.zeros(
                (1,1,self.n,self.n), device=x.device, dtype=x.dtype)
        if positional:
            y = self.layers[i](x,*tail,**kw)
        else:
            y = self.layers[i](hidden_states=x,**kw)
        return tensor_output(y)

    def band(self, x, bidirectional=False):
        for i in range(self.start, self.end):
            x = self.layer(i,x,bidirectional)
        return x

    def read(self, z):
        # The suffix stays causal even in the experimental bidirectional band.
        for i in range(self.end,len(self.layers)):
            z = self.layer(i,z)
        h = self.model.model.norm(z[:,-1:,:])
        return self.model.lm_head(h)[0,-1].float()

    def parity(self, candidates=None):
        pred = self.read(self.band(self.initial))
        err = float((pred-self.native).abs().max())
        if candidates is not None:
            a,b = candidates
            margin_err = float(abs((pred[a]-pred[b])-(self.native[a]-self.native[b])))
        else:
            margin_err = None
        ok = err <= .10 and int(pred.argmax()) == int(self.native.argmax()) and (
            margin_err is None or margin_err <= .05)
        if not ok:
            raise RuntimeError(f"Native replay parity FAILED: max logit error={err}, margin error={margin_err}.")
        return {"max_logit_error":err,"margin_error":margin_err,"argmax_equal":True}


