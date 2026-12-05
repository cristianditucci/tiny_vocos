import torch
from vocos import Vocos
import time
import soundfile as sf
import torchaudio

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


vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
vocos.eval()

# print(vocos)

total_params = 0

for p in vocos.parameters():
    total_params += p.numel()

size_mb = total_params * 4 / (1024 * 1024)

print(f"Total params: {total_params:,} ({size_mb:.2f} MB)")

linear_params = 0

for m in vocos.modules():
    if isinstance(m, torch.nn.Linear):
        for p in m.parameters(): 
            linear_params += p.numel()

print("Linear params:", linear_params)
print("Linear params %:", linear_params / total_params * 100)

torch.set_num_threads(1)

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
    print(mel.shape)
    for n in range(2):
        vocos.decode(mel)

    times = []
    for n in range(5):
        t0 = time.perf_counter()
        y_hat = vocos.decode(mel)
        times.append(time.perf_counter() - t0)

audio_np = y_hat.squeeze(0).numpy()
sf.write("samples/baseline_reconstructed.wav", audio_np, sr)

avg_s = sum(times) / len(times)
rtf = avg_s / duration_s

# Print avg_s * 1000 (in ms), rtf, and 1 / rtf (e.g. Xx faster than real-time).
print(f"Avg time: {avg_s * 1000:.2f} ms, RTF: {rtf:.4f}, Speedup: {1 / rtf:.2f}x")

err = stft_loss(y, y_hat)

print("error:", err)
  