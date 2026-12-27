"""Step 3: evaluate the authors' released checkpoints on the PlantDoc test set (28 classes).

The checkpoints were saved with torch.save(model) (whole pickled object). To avoid
incompatibilities with newer `transformers`, we unpickle them, take their state_dict,
and load it into a freshly built MoE from the authors' model.py.
"""
import argparse
import json
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from common import folder_samples, LeafDataset, predict, save_results


def rebuild(ckpt_path, authors_dir, device):
    sys.path.insert(0, authors_dir)
    from model import Expert, MoE  # authors' code
    old = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = old.state_dict() if hasattr(old, 'state_dict') else old
    n_exp = len({k.split('.')[1] for k in sd if k.startswith('experts.')})
    hid, inp = sd['experts.0.layer1.weight'].shape
    out = sd['experts.0.layer2.weight'].shape[0]
    top_k = getattr(old, 'top_k', n_exp)
    experts = [Expert(inp, hid, out) for _ in range(n_exp)]
    model = MoE(arr_experts=experts, input_dim=inp, top_k=top_k)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    info = {'n_experts': n_exp, 'top_k': int(top_k), 'hidden_dim': int(hid), 'n_outputs': int(out),
            'missing_keys': list(missing), 'unexpected_keys': list(unexpected)}
    return model.to(device), info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--authors_dir', required=True)
    ap.add_argument('--plantdoc', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch_size', type=int, default=32)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, info = rebuild(a.ckpt, a.authors_dir, device)
    print('checkpoint structure:', json.dumps(info))
    proc = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')
    ds = LeafDataset(folder_samples(a.plantdoc), proc)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=2)
    t = time.time()
    probs, labels = predict(model, dl, device)
    m = save_results(a.out, a.name, probs, labels, extra={'checkpoint_info': info,
                                                           'eval_seconds': round(time.time() - t, 1)})
    print(json.dumps({k: v for k, v in m.items() if k != 'checkpoint_info'}, indent=2))
