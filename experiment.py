"""Real frozen Qwen, no token generation: geometry predicts feedback dynamics.

Target: transformers 4.57.6, RTX 3060. A reduced last-position diagnostic,
not a full replication of Gurnee et al.'s corpus-averaged J-lens.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from geometry import fit_geometry, compare_dynamics, unit

WORDS = """dog cat horse sheep bird fish tree flower grass forest river lake sea mountain rain snow wind sun moon cloud fire smoke house door window road train car bike plane bell music voice noise light dark red blue green yellow cold warm hot soft hard rough smooth happy sad fear calm safe danger memory dream thought sleep awake walk run look hear touch speak move stop start open close water coffee bread apple orange lemon stone metal wood glass book chair table room garden city village ocean beach""".split()
CALIBRATION = [
 "The report described several things that had happened during the previous week. The next item was",
 "After considering the available evidence, the researcher made a careful note about",
 "There were a number of different possibilities, but the most interesting one was",
 "The person paused for a moment, then tried to remember what they had noticed about",
 "In the middle of the discussion, someone pointed out another important detail about",
 "A small group sat together and talked about a familiar experience involving",
]
PROMPTS = [
 "A child remembers a sunny garden, hears a dog barking outside and decides whether to go out.",
 "You remember a quiet lake. Rain starts falling outside. You can stay inside or go for a walk.",
 "A friend rings the doorbell. Yesterday you were told to expect a delivery. What is happening?",
]
def save(path, result):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3-1.7B")
    p.add_argument("--device",default="cuda")
    p.add_argument("--dtype",choices=["float16","bfloat16","float32"],default="float16")
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--bands",nargs=3,type=int,default=[4,14,25],metavar=("S","W","M"))
    p.add_argument("--words",type=int,default=64)
    p.add_argument("--contexts",type=int,default=3)
    p.add_argument("--dim",type=int,default=16)
    p.add_argument("--perms",type=int,default=99)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--alpha",type=float,default=.25)
    p.add_argument("--anchor",type=float,default=0.)
    p.add_argument("--epsilon",type=float,default=.03,help="Fraction of last-position baseline L2 norm")
    p.add_argument("--no-rms",action="store_true")
    p.add_argument("--prompt",action="append",help="Repeat for multiple held-out prompts")
    p.add_argument("--seed",type=int,default=20261205)
    p.add_argument("--out",default="results/first.json")
    p.add_argument("--geometry-only",action="store_true")
    c=p.parse_args()
    if not (0<c.alpha<=1 and 0<=c.anchor<=1 and c.epsilon>0 and 1<=c.contexts<=len(CALIBRATION)
            and c.dim>=2 and c.words>=c.dim+8 and c.perms>=1 and 0<=c.warmup<=c.steps):
        p.error("Invalid experiment settings")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    if c.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.manual_seed(c.seed)
    tok=AutoTokenizer.from_pretrained(c.model,local_files_only=c.local_files_only)
    model=AutoModelForCausalLM.from_pretrained(c.model,dtype=getattr(torch,c.dtype),
        attn_implementation="eager",local_files_only=c.local_files_only).to(c.device).eval()
    model.requires_grad_(False)
    n=len(model.model.layers)
    if model.config.model_type!="qwen3" or not 0<=c.bands[0]<c.bands[1]<c.bands[2]<n:
        p.error("Expected Qwen3 and three increasing decoder layer-input indices")
    print("Loaded",c.model,"layers",n,"dtype",c.dtype,flush=True)
    words, ids=[],[]
    rng=np.random.default_rng(c.seed)
    for w in rng.permutation(WORDS):
        i=tok.encode(" "+w,add_special_tokens=False)
        if len(i)==1 and i[0] not in ids:
            words.append(str(w)); ids.append(i[0])
        if len(words)==c.words: break
    train=np.arange(int(len(words)*.75)); test=np.arange(len(train),len(words))
    if len(train)<c.dim or len(test)<4: raise ValueError("Not enough single-token words")
    # Actual VJPs of the pre-normalization final residual, not embedding similarities.
    # Same source/target last token; averaged over neutral calibration contexts.
    lens=np.zeros((3,len(words),model.config.hidden_size),dtype=np.float64)
    unembed=model.get_output_embeddings().weight[ids].detach().float()
    unembed=unembed/unembed.norm(dim=1,keepdim=True).clamp_min(1e-8)
    for ci, prompt in enumerate(CALIBRATION[:c.contexts]):
        captured={}
        hooks=[]
        def hook_at(k):
            def hook(m,a,kw):
                captured[k]=a[0] if a else kw["hidden_states"]
            return hook
        for k in c.bands: hooks.append(model.model.layers[k].register_forward_pre_hook(hook_at(k),with_kwargs=True))
        hooks.append(model.model.norm.register_forward_pre_hook(hook_at(n),with_kwargs=True))
        try:
            input_ids=tok(prompt,return_tensors="pt").input_ids.to(c.device)
            emb=model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
            with torch.enable_grad():
                _=model.model(inputs_embeds=emb,use_cache=False)
                final=captured[n][0,-1].float()
                for j,w in enumerate(words):
                    score=(final*unembed[j]).sum()
                    gradients=torch.autograd.grad(score,[captured[k] for k in c.bands],
                                                  retain_graph=j<len(words)-1)
                    for k,g in enumerate(gradients): lens[k,j]+=g[0,-1].detach().float().cpu().numpy()
        finally:
            for h in hooks: h.remove()
            captured.clear()
        del emb, final, score, gradients, _
        print("Lens context",ci+1,"/",c.contexts,flush=True)
    lens/=c.contexts
    basis,h,null,metrics=fit_geometry(lens,train,test,c.dim,c.perms,c.seed)
    result=dict(status="geometry_complete",config=vars(c),transformers=transformers.__version__,
                torch=torch.__version__,model_revision=getattr(model.config,"_commit_hash",None),
                tied_embeddings=model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr(),
                words=words,token_ids=ids,train=train.tolist(),test=test.tolist(),geometry=metrics,dynamics=[])
    save(c.out,result)
    np.savez_compressed(Path(c.out).with_suffix(".npz"),lens=lens,basis=basis,holonomy=h,null=null)
    print("Held-out edge cosines",[round(e["test_cos"],3) for e in metrics["edges"]],flush=True)
    print("Holonomy phases (degrees)",np.round(np.degrees(metrics["angles_rad"]),1),flush=True)
    print("Most displaced words",[(words[i],round(metrics["word_displacement"][i],3)) for i in np.argsort(metrics["word_displacement"])[-8:][::-1]],flush=True)
    if c.geometry_only: return
    # Native exact decoder call replay, independently of H; geometry is used only for probes.
    from replay import Replay
    b=torch.tensor(basis,device=c.device,dtype=torch.float32)
    lens_t=torch.tensor(unit(lens),device=c.device,dtype=torch.float32)
    for prompt in c.prompt or PROMPTS:
        ids_t=tok(prompt,return_tensors="pt").input_ids.to(c.device)
        with torch.inference_mode():
            r=Replay(model,ids_t,c.bands[0],n)
            parity=r.parity()
            x0=r.initial.float()
            rms0=x0.square().mean(dim=-1,keepdim=True).sqrt()
            def mix(x,z):
                z=z.float()
                if not c.no_rms:
                    z=z*rms0/z.square().mean(dim=-1,keepdim=True).sqrt().clamp_min(1e-8)
                return (1-c.anchor)*((1-c.alpha)*x+c.alpha*z)+c.anchor*x0
            def feedback(x):
                return mix(x,r.band(x.to(r.initial.dtype)))
            x=x0.clone()
            states=[]; bands_trace=[]; xs=[]
            for step in range(c.steps+1):
                if not torch.isfinite(x).all(): raise RuntimeError("Nonfinite recurrence")
                states.append(((x[0,-1]-x0[0,-1])@b).cpu().tolist())
                if step in (0,c.warmup): xs.append((step,x.clone()))
                # Intermediate states are observations, not three independently persistent loops.
                z=x.to(r.initial.dtype)
                snapshots=[]
                for k in range(c.bands[0],n):
                    if k in c.bands:
                        li=c.bands.index(k)
                        snapshots.append((z[0,-1].float()@lens_t[li].T).cpu().tolist())
                    z=r.layer(k,z)
                bands_trace.append(snapshots)
                if step<c.steps: x=mix(x,z)
            end_drift=float((x-x0).norm()/x0.norm().clamp_min(1e-8))
            estimates=[]
            for step,x in xs:
                matrices=[]
                eps0=c.epsilon*float(x[0,-1].norm())
                for eps in (eps0,eps0/2):
                    rows=[]; leakage=[]
                    for i in range(c.dim):
                        d=torch.zeros_like(x); d[0,-1]=eps*b[:,i]
                        response=(feedback(x+d)-feedback(x-d))/(2*eps)
                        row=response[0,-1]@b
                        rows.append(row.cpu().numpy())
                        # Includes all positions and out-of-subspace response.
                        leakage.append(float((response.square().sum()-row.square().sum()).clamp_min(0).sqrt()/response.norm().clamp_min(1e-8)))
                    a=np.stack(rows)
                    metric=compare_dynamics(a,h,null)
                    if c.anchor<1:
                        # Remove the explicit Euler mixing and fixed anchor's scale.
                        # This estimates the derivative of the RMS-adapted band map.
                        bare=(a/(1-c.anchor)-(1-c.alpha)*np.eye(c.dim))/c.alpha
                        metric["unmixed_band"]=compare_dynamics(bare,h,null)
                    metrics2=dict(epsilon=eps,matrix=a.tolist(),leakage_mean=float(np.mean(leakage)),**metric)
                    matrices.append((a,metrics2))
                a0,a1=matrices[0][0],matrices[1][0]
                estimates.append(dict(step=step,relative_epsilon_disagreement=float(np.linalg.norm(a0-a1)/max(np.linalg.norm(a0),1e-12)),
                                      estimates=[m for a,m in matrices]))
            rec=dict(prompt=prompt,parity=parity,trajectory=states,band_lens_dots=bands_trace,local_jacobians=estimates,
                     end_relative_drift=end_drift)
            result["dynamics"].append(rec)
            result["status"]="partial"; save(c.out,result)
            print("Prompt",prompt,flush=True)
            for e in estimates:
                m=e["estimates"][0]
                print("step",e["step"],"complex",m["complex_count"],"radius",round(m["radius"],4),
                      "phase p",round(m["phase_p"],3),"polar p",round(m["polar_p"],3),
                      "leakage",round(m["leakage_mean"],3),"epsilon disagreement",round(e["relative_epsilon_disagreement"],3),flush=True)
    result["status"]="complete";save(c.out,result)
    print("Saved",c.out,flush=True)

if __name__=="__main__": main()
