import torch
import torch.nn as nn
import copy

def compress_vocos_svd(model, rank: int):
    compressed = copy.deepcopy(model)
    for block in compressed.backbone.convnext:
        block.pwconv1 = compress_linear_svd(block.pwconv1, rank)
        block.pwconv2 = compress_linear_svd(block.pwconv2, rank)

    return compressed

def compress_linear_svd(layer: nn.Linear, rank: int) -> nn.Sequential:
    """Replace one big Linear(in, out) with two skinny Linear(in, r) -> Linear(r, out) using SVD."""
    W = layer.weight.data  # shape: (out_features, in_features)

    # 1. Singular Value Decomposition: W = U @ diag(S) @ Vh
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)

    # Safety clamp so rank never exceeds the matrix's maximum possible rank
    rank = min(rank, S.shape[0])

    # 2. Keep only the top `rank` singular values and vectors
    U_r = U[:, :rank]       # (out_features, rank)
    S_r = S[:rank]          # (rank,)
    Vh_r = Vh[:rank, :]     # (rank, in_features)

    # 3. Split sqrt(S) evenly across both matrices so weights stay well-scaled
    sqrt_S = torch.sqrt(S_r)
    W1 = sqrt_S.unsqueeze(1) * Vh_r   # (rank, in_features)
    W2 = U_r * sqrt_S.unsqueeze(0)    # (out_features, rank)

    # 4. Build the two smaller PyTorch layers and copy our SVD weights into them
    has_bias = layer.bias is not None
    first = nn.Linear(layer.in_features, rank, bias=False)
    second = nn.Linear(rank, layer.out_features, bias=has_bias)

    with torch.no_grad():
        first.weight.copy_(W1)
        second.weight.copy_(W2)
        if has_bias:
            second.bias.copy_(layer.bias.data)

    return nn.Sequential(first, second)


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = nn.Linear(512, 1536)
    x = torch.randn(1, 10, 512)
    # Sanity check 1: full rank (512) should reconstruct the exact same output (~0 error)
    full_rank_svd = compress_linear_svd(layer, rank=512)
    with torch.no_grad():
        max_err = (layer(x) - full_rank_svd(x)).abs().max().item()
    print(f"Full-rank (512) max output error : {max_err:.8f}")
    # Sanity check 2: rank 128 should shrink parameters by ~3x
    compressed = compress_linear_svd(layer, rank=128)
    orig_params = sum(p.numel() for p in layer.parameters())
    comp_params = sum(p.numel() for p in compressed.parameters())
    print(f"Original params   : {orig_params:,}")
    print(f"Rank-128 params   : {comp_params:,}  ({orig_params / comp_params:.2f}x smaller)")