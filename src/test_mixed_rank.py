import copy
import soundfile as sf
import torch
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


def compress_mixed(model, covs, block_ranks):
    compressed = copy.deepcopy(model)
    for i, block in enumerate(compressed.backbone.convnext):
        r = block_ranks[i]
        block.pwconv1 = compress_linear_pca_svd(block.pwconv1, covs[f"block{i}.pwconv1"], r)
        block.pwconv2 = compress_linear_pca_svd(block.pwconv2, covs[f"block{i}.pwconv2"], r)
    return compressed


vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
vocos.eval()
covs = torch.load("data/vocos_covs.pt", weights_only=True)

data, file_sr = sf.read("samples/input.mp3", dtype="float32")
if data.ndim == 2:
    data = data.mean(axis=1)
y = torch.from_numpy(data).unsqueeze(0)
if file_sr != SR:
    y = torchaudio.functional.resample(y, file_sr, SR)

with torch.no_grad():
    mel = vocos.feature_extractor(y)
    y_base = vocos.decode(mel)

schedules = {
    "mixed_avg64": [32, 32, 16, 48, 80, 96, 96, 112],
    "mixed_avg32": [16, 16, 8, 24, 40, 48, 48, 56],
}

for name, ranks in schedules.items():
    m = compress_mixed(vocos, covs, ranks)
    size_mb = (sum(p.numel() for p in m.parameters()) * 4) / (1024 ** 2)
    with torch.no_grad():
        y_hat = m.decode(mel)
    print(f"{name:<12} | {size_mb:.2f} MB | vs Base={stft_loss(y_base, y_hat):.4f} | vs Orig={stft_loss(y, y_hat):.4f}")
    sf.write(f"samples/{name}.wav", y_hat.squeeze(0).numpy(), SR)