import time
import torch
import torchaudio
import soundfile as sf
from vocos import Vocos
from svd_compress import compress_vocos_svd

def stft_loss(y_true, y_pred):
    # 1. Trim both waveforms to the exact same length
    min_len = min(y_true.shape[-1], y_pred.shape[-1])
    y_true = y_true[:, :min_len]
    y_pred = y_pred[:, :min_len]

    # 2. Smooth window to prevent sharp cut artifacts in the Fourier transform
    window = torch.hann_window(1024)

    # 3. Convert waveforms -> frequency-magnitude spectrograms
    spec_true = torch.stft(y_true, n_fft=1024, hop_length=256, window=window, return_complex=True).abs()
    spec_pred = torch.stft(y_pred, n_fft=1024, hop_length=256, window=window, return_complex=True).abs()

    # 4. Log scale (matches human loudness perception); clamp avoids log(0)
    log_true = torch.log(spec_true.clamp(min=1e-5))
    log_pred = torch.log(spec_pred.clamp(min=1e-5))

    # 5. Mean absolute difference between the two log-spectrograms (lower = better)
    return torch.nn.functional.l1_loss(log_true, log_pred).item()

torch.set_num_threads(1)
vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
vocos.eval()

sr = 24000
data, file_sr = sf.read("samples/input.mp3", dtype="float32")
if (data.ndim == 2):
    data = data.mean(axis=1)
y = torch.from_numpy(data).unsqueeze(0)
if file_sr != sr:
    y = torchaudio.functional.resample(y, file_sr, sr)
duration_s = y.shape[-1] / sr    

with torch.no_grad():
    mel = vocos.feature_extractor(y)
    y_base = vocos.decode(mel)


for rank in [None, 256, 128, 64, 32]:
    if rank is None:
        model = vocos
    else:
        model = compress_vocos_svd(vocos, rank)

    params = sum(p.numel() for p in model.parameters())
    size_mb = (params * 4) / (1024 ** 2)

    with torch.no_grad():
        for _ in range(2):
            model.decode(mel)

        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            y_hat = model.decode(mel)
            times.append(time.perf_counter() - t0)

    avg_s = sum(times) / len(times)
    rtf = avg_s / duration_s
    err_orig = stft_loss(y, y_hat)
    err_base = stft_loss(y_base, y_hat)

    print(f"Rank={rank} | {size_mb:.2f} MB | {avg_s*1000:.1f} ms | RTF={rtf:.4f} | err_orig={err_orig:.4f} | err_base={err_base:.4f}")

    if rank is not None:
        sf.write(f"samples/svd_rank_{rank}.wav", y_hat.squeeze(0).numpy(), sr)