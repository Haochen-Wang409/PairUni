import json
import os
import pyarrow.parquet as pq
import torch.distributed as dist
import builtins
import random
import numpy as np
import torch


def rank0_print(*args, **kwargs):
    """Print only on rank 0. If distributed environment is not initialized, print on all ranks."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        builtins.print(*args, **kwargs)

def read_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data.append(json.loads(line))
    return data


def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)


def write_json(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


def write_jsonl(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as file:
        for item in data:
            file.write(json.dumps(item, ensure_ascii=False) + '\n')


def read_parquet(file_path):
    table = pq.read_table(file_path)
    df = table.to_pandas()
    dict_list = df.to_dict(orient='records')
    return dict_list


def read_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    return lines


def write_parquet(df, output_path):
    df.to_parquet(output_path, index=False)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    pass
