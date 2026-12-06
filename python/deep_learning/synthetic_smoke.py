"""D0 synthetic CPU probes. Run twice in fresh processes; print machine-readable observations."""
import hashlib
import io
import json
import random
import time

import numpy as np
import torch
from torch import nn


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    array = np.arange(6, dtype=np.float32)
    tensor = torch.from_numpy(array)
    tensor[0] = 2
    assert array[0] == 2 and np.shares_memory(tensor.numpy(), array)
    assert torch.dot(tensor, tensor).item() == 59
    ones = torch.ones(256)
    drop = nn.Dropout(.1)
    assert not torch.equal(drop(ones), drop(ones))
    assert torch.equal(drop.eval()(ones), ones)
    x = torch.randn(1536, 8)
    y = .5 * x[:, :1] - x[:, 1:2]
    model = nn.Sequential(nn.Linear(8,32), nn.ReLU(), nn.Dropout(.1),
                          nn.Linear(32,16), nn.ReLU(), nn.Dropout(.1), nn.Linear(16,1))
    assert sum(p.numel() for p in model.parameters()) == 833
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, foreach=False, fused=False)
    model.eval()
    with torch.no_grad():
        initial = (model(x)-y).square().mean().item()
    model.train()
    start = time.perf_counter()
    for _ in range(10):
        for idx in torch.randperm(len(x)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x[idx])-y[idx]).square().mean()
            loss.backward()
            optimizer.step()
    seconds = time.perf_counter()-start
    model.eval()
    with torch.no_grad():
        forecast = model(x)
        final = (forecast-y).square().mean().item()
    assert final < initial
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    import copy
    restored = copy.deepcopy(model)
    for param in restored.parameters():
        param.data.zero_()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    assert torch.equal(restored(x), forecast)
    lstm = nn.LSTM(3,4,batch_first=True)
    seq = torch.randn(5,7,3,requires_grad=True)
    output, _ = lstm(seq)
    output.square().mean().backward()
    assert output.shape == (5,7,4) and seq.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lstm.parameters())
    digest = hashlib.sha256()
    for value in [*model.parameters(),forecast,output,seq.grad]:
        digest.update(value.detach().numpy().tobytes())
    print(json.dumps(dict(seconds=seconds, initial_mse=initial, final_mse=final,
        state_prediction_lstm_digest=digest.hexdigest(), torch=torch.__version__,
        cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda,
        threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(), batch_size=64,
        epochs=10, examples=1536, steps=240)))


if __name__ == "__main__":
    main()
