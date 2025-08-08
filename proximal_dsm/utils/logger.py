import os, json
from dataclasses import dataclass, asdict
@dataclass
class LogEntry:
    step:int; phase:str; loss:float; dsm_loss:float; prox_loss:float
    fid:float; sigma_min:float; sigma_max:float; tau:float; lr:float
class SimpleLogger:
    def __init__(self, out_dir:str):
        os.makedirs(out_dir, exist_ok=True)
        self.f = open(os.path.join(out_dir, "log.jsonl"), "a")
    def log(self, entry:LogEntry):
        self.f.write(json.dumps(asdict(entry))+"\n"); self.f.flush()
    def close(self): self.f.close()
