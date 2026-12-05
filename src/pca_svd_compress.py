import io
import copy
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from datasets import Audio, load_dataset
from vocos import Vocos

SR = 24000


def collect_covariances(vocos: Vocos, n_clips: int = 40) -> dict[str, torch.Tensor]:
    """Stream diverse speech clips and accumulate X^T @ X for each ConvNeXt Linear layer."""
    covs = {}
    hooks = []

    def make_hook(name: str):
        def hook(module, inputs, output):
            # inputs[0] has shape (batch, time_frames, in_features) -> flatten to (N, in_features)
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).double()
            xtx = x.T @ x  # (in_features, in_features)
            if name not in covs:
                covs[name] = xtx
            else:
                covs[name] += xtx
        return hook

    # Attach wiretaps to all 16 ConvNeXt Linear layers
    for i, block in enumerate(vocos.backbone.convnext):
        hooks.append(block.pwconv1.register_forward_hook(make_hook(f"block{i}.pwconv1")))
        hooks.append(block.pwconv2.register_forward_hook(make_hook(f"block{i}.pwconv2")))

    # Stream multi-speaker clean speech (decode=False lets soundfile read bytes cleanly on Windows)
    ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    vocos.eval()
    with torch.no_grad():
        for idx, row in enumerate(ds):
            if idx >= n_clips:
                break
            data, file_sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if data.ndim == 2:
                data = data.mean(axis=1)
            y = torch.from_numpy(data).unsqueeze(0)
            if file_sr != SR:
                y = torchaudio.functional.resample(y, file_sr, SR)

            mel = vocos.feature_extractor(y)
            _ = vocos.decode(mel)  # triggers all 16 hooks automatically!

            if (idx + 1) % 10 == 0:
                print(f"Calibrated {idx + 1}/{n_clips} clips...")

    # Always remove hooks when done
    for h in hooks:
        h.remove()

    return covs

def compress_linear_pca_svd(layer: nn.Linear, cov: torch.Tensor, rank: int) -> nn.Sequential:
    """Activation-aware SVD using PCA eigendecomposition of C = X^T X."""
    W = layer.weight.data.double()  # (out_features, in_features)

    # 1. PCA eigendecomposition of symmetric covariance C = Q @ diag(eigvals) @ Q.T
    C = 0.5 * (cov.double() + cov.double().T)
    eigvals, Q = torch.linalg.eigh(C)

    # Tiny damping prevents division by zero on dead/tiny directions
    eps = 1e-5 * eigvals.mean().clamp(min=1e-12)
    eigvals = eigvals.clamp(min=0.0) + eps

    # 2. Speech-weighting matrix S = Q @ sqrt(Lambda) and its inverse S_inv = sqrt(Lambda)^-1 @ Q.T
    sqrt_eig = torch.sqrt(eigvals)
    S = Q * sqrt_eig.unsqueeze(0)                  # (in_features, in_features)
    S_inv = (1.0 / sqrt_eig).unsqueeze(1) * Q.T    # (in_features, in_features)

    # 3. SVD on the speech-weighted matrix (W @ S)
    U, sig, Vh = torch.linalg.svd(W @ S, full_matrices=False)
    rank = min(rank, sig.shape[0])

    U_r = U[:, :rank]
    sig_r = sig[:rank]
    Vh_r = Vh[:rank, :]

    # 4. Split sqrt(sig) and map W1 back into original coordinates with S_inv
    sqrt_sig = torch.sqrt(sig_r)
    W1 = ((sqrt_sig.unsqueeze(1) * Vh_r) @ S_inv).float()
    W2 = (U_r * sqrt_sig.unsqueeze(0)).float()

    # 5. Build the two skinny PyTorch layers
    has_bias = layer.bias is not None
    first = nn.Linear(layer.in_features, rank, bias=False)
    second = nn.Linear(rank, layer.out_features, bias=has_bias)

    with torch.no_grad():
        first.weight.copy_(W1)
        second.weight.copy_(W2)
        if has_bias:
            second.bias.copy_(layer.bias.data)

    return nn.Sequential(first, second)


def compress_vocos_pca_svd(model: nn.Module, covs: dict[str, torch.Tensor], rank: int) -> nn.Module:
    """Compress all 16 ConvNeXt Linear layers using their speech activation covariances."""
    compressed = copy.deepcopy(model)
    for i, block in enumerate(compressed.backbone.convnext):
        block.pwconv1 = compress_linear_pca_svd(block.pwconv1, covs[f"block{i}.pwconv1"], rank)
        block.pwconv2 = compress_linear_pca_svd(block.pwconv2, covs[f"block{i}.pwconv2"], rank)
    return compressed

def pick_rank_by_energy(layer: nn.Linear, cov: torch.Tensor, energy: float, min_rank: int = 16) -> int:
    """Choose the smallest SVD rank that preserves `energy` (e.g. 0.90) of speech output variance."""
    W = layer.weight.data.double()
    C = 0.5 * (cov.double() + cov.double().T)
    eigvals, Q = torch.linalg.eigh(C)
    eps = 1e-5 * eigvals.mean().clamp(min=1e-12)
    S = Q * torch.sqrt(eigvals.clamp(min=0.0) + eps).unsqueeze(0)

    sig = torch.linalg.svdvals(W @ S)  # fast: computes singular values only!
    cum_energy = torch.cumsum(sig ** 2, dim=0) / torch.sum(sig ** 2)

    rank = int((cum_energy < energy).sum().item()) + 1
    # Never exceed the parameter break-even point of a 2-layer split
    max_useful = (layer.in_features * layer.out_features) // (layer.in_features + layer.out_features)
    return max(min_rank, min(rank, max_useful))


def compress_vocos_adaptive_pca_svd(model: nn.Module, covs: dict[str, torch.Tensor], energy: float):
    """Compress each of the 16 layers with its own energy-based rank."""
    compressed = copy.deepcopy(model)
    ranks = {}
    for i, block in enumerate(compressed.backbone.convnext):
        for name in ("pwconv1", "pwconv2"):
            key = f"block{i}.{name}"
            layer = getattr(block, name)
            r = pick_rank_by_energy(layer, covs[key], energy)
            ranks[key] = r
            setattr(block, name, compress_linear_pca_svd(layer, covs[key], r))
    return compressed, ranks

if __name__ == "__main__":
    
    torch.set_num_threads(1)
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    covs = collect_covariances(vocos, n_clips=40)
    import os; os.makedirs("data", exist_ok=True); torch.save(covs, "data/vocos_covs.pt")
    print(f"Collected {len(covs)} covariance matrices!")
    print("block0.pwconv1 shape:", covs["block0.pwconv1"].shape)
    print("block0.pwconv2 shape:", covs["block0.pwconv2"].shape)