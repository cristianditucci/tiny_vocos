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


# Notice: NO set_num_threads(1) here -> uses all CPU cores for fast math!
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

print("\nBlock | pwconv1 (r=32) | pwconv2 (r=32) | Both (r=32)")
print("-" * 56)

for i, block in enumerate(vocos.backbone.convnext):
    orig1, orig2 = block.pwconv1, block.pwconv2
    c1 = compress_linear_pca_svd(orig1, covs[f"block{i}.pwconv1"], rank=32)
    c2 = compress_linear_pca_svd(orig2, covs[f"block{i}.pwconv2"], rank=32)

    with torch.no_grad():
        block.pwconv1 = c1
        err1 = stft_loss(y_base, vocos.decode(mel))

        block.pwconv1, block.pwconv2 = orig1, c2
        err2 = stft_loss(y_base, vocos.decode(mel))

        block.pwconv1, block.pwconv2 = c1, c2
        err_both = stft_loss(y_base, vocos.decode(mel))

    # Restore original block before moving to the next one
    block.pwconv1, block.pwconv2 = orig1, orig2
    print(f"  {i}   |     {err1:.4f}     |     {err2:.4f}     |   {err_both:.4f}")
    