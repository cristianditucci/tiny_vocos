import copy
import time
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from vocos import Vocos

SR = 24000


def stft_loss(y_true, y_pred):
    min_len = min(y_true.shape[-1], y_pred.shape[-1])
    y_true, y_pred = y_true[:, :min_len], y_pred[:, :min_len]
    w = torch.hann_window(1024)
    s1 = torch.stft(y_true, 1024, 256, window=w, return_complex=True).abs()
    s2 = torch.stft(y_pred, 1024, 256, window=w, return_complex=True).abs()
    return torch.nn.functional.l1_loss(torch.log(s1.clamp(min=1e-5)), torch.log(s2.clamp(min=1e-5))).item()


def prune_vocos_neurons(model: nn.Module, covs: dict, keep_h: int) -> nn.Module:
    """Physically delete the weakest hidden neurons (1536 -> keep_h) inside every ConvNeXt block."""
    pruned = copy.deepcopy(model)
    for i, block in enumerate(pruned.backbone.convnext):
        # Diagonal of X^T X = sum of squared speech activations for each of the 1536 neurons
        act_rms = torch.sqrt(torch.diag(covs[f"block{i}.pwconv2"]).clamp(min=0.0))
        w_norm = block.pwconv2.weight.data.double().norm(dim=0)
        scores = act_rms * w_norm

        idx = torch.topk(scores, keep_h).indices.sort().values

        new1 = nn.Linear(block.pwconv1.in_features, keep_h, bias=True)
        new2 = nn.Linear(keep_h, block.pwconv2.out_features, bias=True)

        with torch.no_grad():
            new1.weight.copy_(block.pwconv1.weight[idx, :])  # keep top output rows
            new1.bias.copy_(block.pwconv1.bias[idx])
            new2.weight.copy_(block.pwconv2.weight[:, idx])  # keep matching input columns
            new2.bias.copy_(block.pwconv2.bias)

        block.pwconv1 = new1
        block.pwconv2 = new2
    return pruned


torch.set_num_threads(1)
vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
vocos.eval()
covs = torch.load("data/vocos_covs.pt", weights_only=True)

data, file_sr = sf.read("samples/input.mp3", dtype="float32")
if data.ndim == 2:
    data = data.mean(axis=1)
y = torch.from_numpy(data).unsqueeze(0)
if file_sr != SR:
    y = torchaudio.functional.resample(y, file_sr, SR)
duration_s = y.shape[-1] / SR

with torch.no_grad():
    mel = vocos.feature_extractor(y)
    y_base = vocos.decode(mel)

print("\nHidden | Size (MB) | CPU (ms) |   RTF  | vs Base | vs Orig")
print("-" * 62)

for keep_h in [512, 256, 128]:
    m = prune_vocos_neurons(vocos, covs, keep_h)
    size_mb = (sum(p.numel() for p in m.parameters()) * 4) / (1024 ** 2)

    with torch.no_grad():
        for _ in range(2):
            m.decode(mel)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            y_hat = m.decode(mel)
            times.append(time.perf_counter() - t0)

    avg_s = sum(times) / len(times)
    print(
        f"{keep_h:>6} | {size_mb:9.2f} | {avg_s*1000:8.1f} | {avg_s/duration_s:6.4f} | "
        f"{stft_loss(y_base, y_hat):7.4f} | {stft_loss(y, y_hat):7.4f}"
    )
    sf.write(f"samples/pruned_h{keep_h}.wav", y_hat.squeeze(0).numpy(), SR)