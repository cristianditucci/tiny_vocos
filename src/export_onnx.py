import os
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from vocos import Vocos

from svd_compress import compress_vocos_svd

SR = 24000


def stft_loss(y_true, y_pred):
    min_len = min(y_true.shape[-1], y_pred.shape[-1])
    y_true, y_pred = y_true[:, :min_len], y_pred[:, :min_len]
    w = torch.hann_window(1024)
    s1 = torch.stft(y_true, 1024, 256, window=w, return_complex=True).abs()
    s2 = torch.stft(y_pred, 1024, 256, window=w, return_complex=True).abs()
    return torch.nn.functional.l1_loss(torch.log(s1.clamp(min=1e-5)), torch.log(s2.clamp(min=1e-5))).item()


class VocosSpectralONNX(nn.Module):
    """Exports 100% of Vocos's neural layers (backbone + head.out -> real, imag) with no complex tensors."""
    def __init__(self, vocos: Vocos):
        super().__init__()
        self.backbone = vocos.backbone
        self.out = vocos.head.out

    def forward(self, mel: torch.Tensor):
        x = self.backbone(mel)
        x = self.out(x).transpose(1, 2)
        mag, phase = x.chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        return mag * torch.cos(phase), mag * torch.sin(phase)


def bench_onnx(onnx_path: str, mel_np: np.ndarray, istft_fn, duration_s: float, runs: int = 5):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # Strict 1-core CPU benchmark!
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def run_once():
        real, imag = sess.run(None, {"mel": mel_np})
        spec = torch.complex(torch.from_numpy(real), torch.from_numpy(imag))
        return istft_fn(spec)

    for _ in range(2):  # warmup
        _ = run_once()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        y_hat = run_once()
        times.append(time.perf_counter() - t0)

    avg_s = sum(times) / len(times)
    size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
    return y_hat, size_mb, avg_s * 1000.0, avg_s / duration_s


def main() -> None:
    torch.set_num_threads(1)

    # 1. Load original Vocos + unseen test clip
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    vocos.eval()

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

    # 2. Rebuild Rank-32 student architecture & load your Colab distilled weights
    ckpt = torch.load("data/distilled_vocos_r32_longer_training.pt", map_location="cpu", weights_only=True)
    rank = ckpt["rank"]
    student = compress_vocos_svd(vocos, rank=rank)
    student.load_state_dict(ckpt["state_dict"])
    student.eval()

    # Benchmark Distilled FP32 in PyTorch (1 core)
    with torch.no_grad():
        for _ in range(2):
            student.decode(mel)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            y_pt = student.decode(mel)
            times.append(time.perf_counter() - t0)
    pt_ms = (sum(times) / len(times)) * 1000.0
    pt_mb = (sum(p.numel() for p in student.parameters()) * 4) / (1024 ** 2)
    sf.write(f"samples/distilled_r{rank}_fp32.wav", y_pt.squeeze(0).numpy(), SR)

    # 3. Export FP32 ONNX (supports dynamic audio length!)
    fp32_onnx = f"data/vocos_r{rank}_fp32.onnx"
    int8_onnx = f"data/vocos_r{rank}_int8.onnx"
    wrapper = VocosSpectralONNX(student).eval()

    torch.onnx.export(
        wrapper,
        (mel,),
        fp32_onnx,
        opset_version=17,
        dynamo=False,
        input_names=["mel"],
        output_names=["real", "imag"],
        dynamic_axes={"mel": {0: "batch", 2: "frames"}, "real": {0: "batch", 2: "frames"}, "imag": {0: "batch", 2: "frames"}},
    )

    # 4. Dynamic INT8 Quantization (quantize heavy MatMul/Gemm layers -> 4x smaller!)
    quantize_dynamic(
        fp32_onnx,
        int8_onnx,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # 5. Benchmark FP32 ONNX & INT8 ONNX on 1 CPU core
    mel_np = mel.numpy()
    y_onnx32, mb32, ms32, rtf32 = bench_onnx(fp32_onnx, mel_np, student.head.istft, duration_s)
    y_onnx8, mb8, ms8, rtf8 = bench_onnx(int8_onnx, mel_np, student.head.istft, duration_s)
    sf.write(f"samples/distilled_r{rank}_int8_onnx.wav", y_onnx8.squeeze(0).numpy(), SR)

    print("\nModel                     | Size (MB) | 1-Core CPU |   RTF  | vs Base | vs Orig")
    print("-" * 82)
    print(f"Distilled r{rank} PyTorch FP32 | {pt_mb:9.2f} | {pt_ms:7.1f} ms | {pt_ms/1000/duration_s:6.4f} | {stft_loss(y_base, y_pt):7.4f} | {stft_loss(y, y_pt):7.4f}")
    print(f"Distilled r{rank} ONNX FP32    | {mb32:9.2f} | {ms32:7.1f} ms | {rtf32:6.4f} | {stft_loss(y_base, y_onnx32):7.4f} | {stft_loss(y, y_onnx32):7.4f}")
    print(f"Distilled r{rank} ONNX INT8    | {mb8:9.2f} | {ms8:7.1f} ms | {rtf8:6.4f} | {stft_loss(y_base, y_onnx8):7.4f} | {stft_loss(y, y_onnx8):7.4f}")


if __name__ == "__main__":
    main()