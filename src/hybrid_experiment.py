import copy
import time
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from vocos import Vocos

from pca_svd_compress import compress_linear_pca_svd

SR = 24000


def stft_loss(y_true, y_pred):
    min_len = min(y_true.shape[-1], y_pred.shape[-1])
    y_true, y_pred = y_true[:, :min_len], y_pred[:, :min_len]
    w = torch.hann_window(1024)
    s1 = torch.stft(y_true, 1024, 256, window=w, return_complex=True).abs()
    s2 = torch.stft(y_pred, 1024, 256, window=w, return_complex=True).abs()
    return torch.nn.functional.l1_loss(torch.log(s1.clamp(min=1e-5)), torch.log(s2.clamp(min=1e-5))).item()


def compress_hybrid(model: nn.Module, covs: dict, keep_h: int, rank: int) -> nn.Module:
    """Step 1: Prune dead hidden neurons (1536 -> keep_h). Step 2: Apply PCA-SVD with higher `rank`."""
    hybrid = copy.deepcopy(model)
    for i, block in enumerate(hybrid.backbone.convnext):
        cov1 = covs[f"block{i}.pwconv1"]
        cov2 = covs[f"block{i}.pwconv2"]

        # 1. Structured neuron pruning (1536 -> keep_h)
        act_rms = torch.sqrt(torch.diag(cov2).clamp(min=0.0))
        w_norm = block.pwconv2.weight.data.double().norm(dim=0)
        idx = torch.topk(act_rms * w_norm, keep_h).indices.sort().values

        new1 = nn.Linear(block.pwconv1.in_features, keep_h, bias=True)
        new2 = nn.Linear(keep_h, block.pwconv2.out_features, bias=True)
        with torch.no_grad():
            new1.weight.copy_(block.pwconv1.weight[idx, :])
            new1.bias.copy_(block.pwconv1.bias[idx])
            new2.weight.copy_(block.pwconv2.weight[:, idx])
            new2.bias.copy_(block.pwconv2.bias)

        # 2. PCA-SVD on the smaller pruned matrices (slice cov2 to the surviving `idx` neurons!)
        cov2_pruned = cov2[idx][:, idx]
        block.pwconv1 = compress_linear_pca_svd(new1, cov1, rank)
        block.pwconv2 = compress_linear_pca_svd(new2, cov2_pruned, rank)
    return hybrid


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

# Exact same parameter budgets (~11.6 MB and ~7.6 MB) as Pure PCA-SVD r=64 and r=32!
configs = [
    ("11.6MB (h=1024, r=85)", 1024, 85),
    ("11.6MB (h=768,  r=102)", 768, 102),
    ("11.6MB (h=512,  r=128)", 512, 128),
    (" 7.6MB (h=1024, r=43)", 1024, 43),
    (" 7.6MB (h=768,  r=51)", 768, 51),
]

print("\nConfig                  | Size (MB) | CPU (ms) |   RTF  | vs Base | vs Orig")
print("-" * 78)

for label, keep_h, rank in configs:
    m = compress_hybrid(vocos, covs, keep_h, rank)  # uses all CPU cores for fast SVD!
    size_mb = (sum(p.numel() for p in m.parameters()) * 4) / (1024 ** 2)

    # Pin to 1 core ONLY for the speed benchmark, then restore!
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(2):
            m.decode(mel)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            y_hat = m.decode(mel)
            times.append(time.perf_counter() - t0)
    torch.set_num_threads(4)

    avg_s = sum(times) / len(times)
    print(
        f"{label:<23} | {size_mb:9.2f} | {avg_s*1000:8.1f} | {avg_s/duration_s:6.4f} | "
        f"{stft_loss(y_base, y_hat):7.4f} | {stft_loss(y, y_hat):7.4f}"
    )
    sf.write(f"samples/hybrid_h{keep_h}_r{rank}.wav", y_hat.squeeze(0).numpy(), SR)