"""Local CUDA Qwen backend. Journal each real attempt and require verified full layer offload."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def _write(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n");tmp.replace(path)


class LocalQwen:
    def __init__(self,model_path,journal,*,limit=12):
        import llama_cpp
        self.api=llama_cpp;self.dir=Path(journal);self.dir.mkdir(parents=True,exist_ok=True);self.limit=limit;self.last=None
        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError("Qwen requires a CUDA-enabled llama.cpp runtime and a visible GPU")
        hardware=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total",
                                          "--format=csv,noheader"],text=True).strip()
        log=self.dir.parent/("gpu_load_"+str(time.time_ns())+".log")
        t=time.perf_counter()
        with log.open("w") as stream:
            sys.stderr.flush();original=os.dup(2)
            try:
                os.dup2(stream.fileno(),2)
                self.model=llama_cpp.Llama(model_path=str(model_path),n_ctx=4096,n_batch=512,n_threads=1,n_threads_batch=1,
                                          main_gpu=0,n_gpu_layers=-1,offload_kqv=True,seed=20261121,no_perf=False,verbose=True)
            finally:
                ctypes.CDLL(None).fflush(None);sys.stderr.flush();os.dup2(original,2);os.close(original)
        self.load_s=time.perf_counter()-t
        pairs=re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU",log.read_text(errors="replace"),re.I)
        if not pairs or int(pairs[-1][0])<=0 or pairs[-1][0]!=pairs[-1][1]:
            raise RuntimeError("backend has not verified full GPU offload; inspect "+log.name)
        self.meta=dict(version=llama_cpp.__version__,architecture=self.model.metadata.get("general.architecture"),
                       weights=self.model.metadata.get("general.name"),load_s=self.load_s,threads=1,device="CUDA",
                       gpu=hardware,gpu_layers=int(pairs[-1][0]),total_layers=int(pairs[-1][1]),load_log=log.name,
                       context_tokens=4096,temperature=0,seed=20261121)
        _write(self.dir.parent/"gpu_backend.json",self.meta)

    def ask(self,purpose,system,user,schema,max_tokens=96,*,reuse=True):
        prompt=f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        key=hashlib.sha256(json.dumps([purpose,prompt,schema,max_tokens],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        records=sorted(self.dir.glob("request-*.json"))
        for file in records if reuse else ():
            prior=json.loads(file.read_text())
            if prior["key"]==key and prior["status"]=="OK":
                self.last=dict(prior,recovered=True);return prior["response"]
        if len(records)>=self.limit:raise RuntimeError("real Qwen request cap reached")
        filename=self.dir/f"request-{len(records)+1:02d}.json"
        row=dict(number=len(records)+1,purpose=purpose,key=key,model=self.meta,prompt=prompt,schema=schema,
                 status="STARTED",external_api_cost_CNY=0,utc_start=time.time(),max_tokens=max_tokens)
        _write(filename,row);start=time.perf_counter()
        try:
            gram=self.api.LlamaGrammar.from_json_schema(json.dumps(schema),verbose=False)
            self.model.reset();self.api.llama_perf_context_reset(self.model._ctx.ctx)
            tok=len(self.model.tokenize(prompt.encode(),add_bos=True,special=True))
            first=None;parts=[]
            for chunk in self.model.create_completion(prompt,grammar=gram,max_tokens=max_tokens,temperature=0,
                         top_k=1,stream=True,stop=["<|im_end|>"],seed=20261121):
                part=chunk["choices"][0]["text"]
                if part and first is None:
                    first=time.perf_counter()-start
                    marker=self.dir.parent/"gpu_first_token.json"
                    if not marker.exists():
                        _write(marker,dict(utc=time.time(),pid=os.getpid(),purpose=purpose,request=row["number"],
                                           device="CUDA",offloaded_layers=self.meta["gpu_layers"],total_layers=self.meta["total_layers"],
                                           ttft_s=first))
                        print("QWEN_GPU_FIRST_TOKEN",purpose,self.meta["gpu_layers"],flush=True)
                parts.append(part)
            text="".join(parts);end=time.perf_counter()
            row["raw"]=text;native=self.api.llama_perf_context(self.model._ctx.ctx)
            row.update(ttft_s=first,wall_s=end-start,prompt_tokens=tok,output_tokens_retokenized=len(self.model.tokenize(text.encode(),add_bos=False)),
                       prompt_eval_s=native.t_p_eval_ms/1000,decode_s=native.t_eval_ms/1000,
                       prompt_eval_tokens=int(native.n_p_eval),decode_eval_steps=int(native.n_eval))
            value=json.loads(text);row.update(status="OK",response=value);return value
        except BaseException as exc:
            row.update(status="FAIL",error=repr(exc));raise
        finally:
            row["service_s"]=time.perf_counter()-start;row["utc_end"]=time.time();self.last=dict(row,recovered=False)
            _write(filename,row)
