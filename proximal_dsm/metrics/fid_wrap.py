import os
from cleanfid import fid
def compute_fid(sample_dir:str, dataset_name:str='cifar10', dataset_split:str='test', dataset_res:int=32) -> float:
    assert os.path.isdir(sample_dir), f"{sample_dir} not found"
    return float(fid.compute_fid(sample_dir, dataset_name=dataset_name, dataset_res=dataset_res, dataset_split=dataset_split))
