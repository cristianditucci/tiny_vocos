import io
import os
import random
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader, TensorDataset
from vocos import Vocos

from pca_svd_compress import collect_covariances, compress_vocos_pca_svd

SR = 24000
CROP_LEN = SR * 2  # 2-second training crops (48,000 samples)
RANK = 32
N_TRAIN_CLIPS = 600
EPOCHS = 25
BATCH_SIZE = 16


def multi_res_stft_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    min_len = min(y_true.shape[-1], y_pred.shape[-1])
    y_true, y_pred = y_true[:, :min_len], y_pred[:, :min_len]
    loss = 0.0
    for n_fft in (512, 1024, 2048):
        w = torch.hann_window(n_fft, device=y_true.device)
        s1 = torch.stft(y_true, n_fft, n_fft // 4, window=w, return_complex=True).abs()
        s2 = torch.stft(y_pred, n_fft, n_fft // 4, window=w, return_complex=True).abs()
        # Both linear magnitude + log magnitude keep speech crisp and clean
        loss += F.l1_loss(s1, s2) + F.l1_loss(
            torch.log(s1.clamp(min=1e-5)), torch.log(s2.clamp(min=1e-5))
        )
    return loss / 3.0


def load_training_crops(n_clips: int) -> torch.Tensor:
    """Stream clean multi-speaker clips from LibriSpeech train.100 (zero overlap with validation/test!)."""
    print(f"Streaming {n_clips} training clips from LibriSpeech train.100...")
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    crops = []
    for row in ds:
        if len(crops) >= n_clips:
            break
        data, file_sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)
        y = torch.from_numpy(data).unsqueeze(0)
        if file_sr != SR:
            y = torchaudio.functional.resample(y, file_sr, SR)
        if y.shape[-1] < CROP_LEN:
            continue

        # Take up to 2 random 2-second crops per utterance for extra diversity
        for _ in range(2):
            start = random.randint(0, y.shape[-1] - CROP_LEN)
            crops.append(y[0, start : start + CROP_LEN])
            if len(crops) >= n_clips:
                break

        if len(crops) % 100 == 0:
            print(f"  Loaded {len(crops)}/{n_clips} crops...")

    return torch.stack(crops)  # shape: (n_clips, 48000)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Teacher & initialize tiny Student from PCA-SVD Rank 32 on CPU
    teacher = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    os.makedirs("data", exist_ok=True)
    if os.path.exists("data/vocos_covs.pt"):
        covs = torch.load("data/vocos_covs.pt", weights_only=True)
    else:
        covs = collect_covariances(teacher, n_clips=40)
        torch.save(covs, "data/vocos_covs.pt")

    student = compress_vocos_pca_svd(teacher, covs, rank=RANK)

    teacher = teacher.to(device)
    student = student.to(device)

    # 2. Load multi-speaker training crops into RAM (~115 MB total -> super fast GPU epochs!)
    crops = load_training_crops(N_TRAIN_CLIPS)
    loader = DataLoader(TensorDataset(crops), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # 3. Optimizer & cosine LR schedule
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    # 4. Knowledge Distillation loop
    student.train()
    for epoch in range(1, EPOCHS + 1):
        running_stft, running_feat = 0.0, 0.0
        for (y_batch,) in loader:
            y_batch = y_batch.to(device)

            with torch.no_grad():
                mel = teacher.feature_extractor(y_batch)
                t_feat = teacher.backbone(mel)
                t_audio = teacher.head(t_feat)

            s_feat = student.backbone(mel)
            s_audio = student.head(s_feat)

            loss_feat = F.l1_loss(s_feat, t_feat)
            loss_stft = multi_res_stft_loss(t_audio, s_audio)
            loss = loss_stft + 2.0 * loss_feat

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()

            running_stft += loss_stft.item()
            running_feat += loss_feat.item()

        scheduler.step()
        n = len(loader)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | STFT Loss: {running_stft/n:.4f} | "
            f"Feat Loss: {running_feat/n:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}"
        )

    # 5. Save the tiny distilled checkpoint (~7.6 MB!)
    out_path = f"data/distilled_vocos_r{RANK}.pt"
    torch.save({"rank": RANK, "state_dict": student.cpu().state_dict()}, out_path)
    print(f"\nSaved distilled Rank-{RANK} student to {out_path}!")


if __name__ == "__main__":
    main()