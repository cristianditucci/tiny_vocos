import os
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos

from svd_compress import compress_vocos_svd
from pca_svd_compress import collect_covariances, compress_vocos_pca_svd

SR = 24000


def stft_loss(y_true, y_pred):
    min_len = min(y_true.shape[-1], y_pred.shape[-1])
    y_true, y_pred = y_true[:, :min_len], y_pred[:, :min_len]
    w = torch.hann_window(1024)
    s1 = torch.stft(y_true, 1024, 256, window=w, return_complex=True).abs()
    s2 = torch.stft(y_pred, 1024, 256, window=w, return_complex=True).abs()
    return torch.nn.functional.l1_loss(torch.log(s1.clamp(min=1e-5)), torch.log(s2.clamp(min=1e-5))).item()


torch.set_num_threads(1)
vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
vocos.eval()

# Load saved covariances (or collect & save once)
os.makedirs("data", exist_ok=True)
if os.path.exists("data/vocos_covs.pt"):
    covs = torch.load("data/vocos_covs.pt", weights_only=True)
else:
    covs = collect_covariances(vocos, n_clips=40)
    torch.save(covs, "data/vocos_covs.pt")

# Load your UNSEEN test clip
data, file_sr = sf.read("samples/input.mp3", dtype="float32")
if data.ndim == 2:
    data = data.mean(axis=1)
y = torch.from_numpy(data).unsqueeze(0)
if file_sr != SR:
    y = torchaudio.functional.resample(y, file_sr, SR)

with torch.no_grad():
    mel = vocos.feature_extractor(y)
    y_base = vocos.decode(mel)

print("\nRank | Size (MB) | Naive SVD (vs Base) | PCA-SVD (vs Base) | Naive (vs Orig) | PCA-SVD (vs Orig)")
print("-" * 96)

for rank in [256, 128, 64, 32]:
    m_svd = compress_vocos_svd(vocos, rank)
    m_pca = compress_vocos_pca_svd(vocos, covs, rank)

    size_mb = (sum(p.numel() for p in m_pca.parameters()) * 4) / (1024 ** 2)

    with torch.no_grad():
        y_svd = m_svd.decode(mel)
        y_pca = m_pca.decode(mel)

    print(
        f"{rank:>4} | {size_mb:9.2f} | "
        f"{stft_loss(y_base, y_svd):19.4f} | {stft_loss(y_base, y_pca):17.4f} | "
        f"{stft_loss(y, y_svd):15.4f} | {stft_loss(y, y_pca):17.4f}"
    )

    sf.write(f"samples/pca_svd_rank_{rank}.wav", y_pca.squeeze(0).numpy(), SR)

from pca_svd_compress import compress_vocos_adaptive_pca_svd

print("\nEnergy | Size (MB) | Adaptive PCA (vs Base) | Adaptive PCA (vs Orig) | Ranks (min..max)")
print("-" * 92)
for energy in [0.95, 0.90, 0.85, 0.80]:
    m_adapt, ranks = compress_vocos_adaptive_pca_svd(vocos, covs, energy)
    size_mb = (sum(p.numel() for p in m_adapt.parameters()) * 4) / (1024 ** 2)
    with torch.no_grad():
        y_adapt = m_adapt.decode(mel)
    print(
        f"{energy:6.2f} | {size_mb:9.2f} | "
        f"{stft_loss(y_base, y_adapt):22.4f} | {stft_loss(y, y_adapt):22.4f} | "
        f"{min(ranks.values())}..{max(ranks.values())}"
    )
    print("   Per-layer ranks:", list(ranks.values()))