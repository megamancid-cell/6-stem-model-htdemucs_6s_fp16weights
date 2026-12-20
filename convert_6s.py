import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from demucs.pretrained import get_model

SEGMENT_SAMPLES = 343980
NFFT = 4096
HOP = 1024
HALF_BINS = NFFT // 2  # 2048 (matches demucs dropping Nyquist bin)


class RealSTFT(nn.Module):
    """Pure real-valued STFT using Conv1d (zero complex tensors)."""
    def __init__(self, n_fft=NFFT, hop_length=HOP):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop_length
        self.pad = n_fft // 2
        window = torch.hann_window(n_fft, periodic=True)
        n = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(HALF_BINS, dtype=torch.float32)[:, None]
        angle = 2.0 * math.pi * k * n[None, :] / n_fft
        norm = 1.0 / math.sqrt(n_fft)  # matches demucs spectro(normalized=True)
        cos_k = (torch.cos(angle) * window[None, :]) * norm
        sin_k = (-torch.sin(angle) * window[None, :]) * norm
        self.register_buffer("kernel", torch.cat([cos_k, sin_k], dim=0)[:, None, :])

    def forward(self, x):
        # x: [B, C, L] -> returns [B, C, 2, HALF_BINS, T]
        B, C, L = x.shape
        x_flat = x.reshape(B * C, 1, L)
        x_pad = F.pad(x_flat, (self.pad, self.pad), mode="reflect")
        out = F.conv1d(x_pad, self.kernel, stride=self.hop)  # [B*C, 2*F, T]
        T = out.shape[-1]
        re = out[:, :HALF_BINS, :]
        im = out[:, HALF_BINS:, :]
        out = torch.stack([re, im], dim=1)  # [B*C, 2, F, T]
        return out.reshape(B, C, 2, HALF_BINS, T)


class HTDemucs6sCoreML(nn.Module):
    """CoreML-safe wrapper that bypasses Demucs' dynamic int() / complex STFT."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.stft = RealSTFT(NFFT, HOP)

        # Precompute exact fixed padding sizes for SEGMENT_SAMPLES = 343980
        self.hl = HOP
        self.le = int(math.ceil(SEGMENT_SAMPLES / HOP))          # 336
        self.pad = (HOP // 2) * 3                                # 1536
        self.pad_right = self.pad + self.le * HOP - SEGMENT_SAMPLES
        # Build fixed iSTFT overlap-add weights using Hann window
        window = torch.hann_window(NFFT, periodic=True)
        n = torch.arange(NFFT, dtype=torch.float32)
        k = torch.arange(HALF_BINS, dtype=torch.float32)[:, None]
        angle = 2.0 * math.pi * k * n[None, :] / NFFT
        # Normalized inverse DFT (DC/middle bins scaled by 2 for one-sided rFFT)
        scale = torch.full((HALF_BINS, 1), 2.0 / math.sqrt(NFFT), dtype=torch.float32)
        scale[0, 0] = 1.0 / math.sqrt(NFFT)
        cos_inv = torch.cos(angle) * scale * window[None, :]
        sin_inv = -torch.sin(angle) * scale * window[None, :]
        self.register_buffer("inv_kernel", torch.cat([cos_inv, sin_inv], dim=0)[:, None, :])
        self.register_buffer("win_sq", (window ** 2)[None, None, :])

    def _real_ispec(self, z_ri, out_len=SEGMENT_SAMPLES):
        # z_ri: [B, S, C, 2, F, T]
        B, S, C, _, Fr, T = z_ri.shape
        x = z_ri.reshape(B * S * C, 2 * Fr, T)
        wav = F.conv_transpose1d(x, self.inv_kernel, stride=self.hl)
        # Window-squared envelope for OLA normalization
        ones = torch.ones((1, 1, T), dtype=wav.dtype, device=wav.device)
        win_env = F.conv_transpose1d(ones, self.win_sq, stride=self.hl).clamp_min(1e-8)
        wav = wav / win_env
        start = NFFT // 2 + self.pad
        wav = wav[:, :, start:start + out_len]
        return wav.reshape(B, S, C, out_len)

    def forward(self, mix):
        # mix: [1, 2, 343980]
        m = self.model
        # Pad time signal to fixed length matching Demucs' _spec()
        mix_pad = F.pad(mix, (self.pad, self.pad_right), mode="reflect")
        # Compute real/imag STFT -> [B, C, 2, F, T_raw]
        z_ri = self.stft(mix_pad)
        # Demucs drops the first 2 and last 2 frames to match le=336
        z_ri = z_ri[..., 2:2 + self.le]
        # Stack real & imag into channels: [B, C*2, F, T] (cac=True)
        B, C, _, Fr, T = z_ri.shape
        x = z_ri.reshape(B, C * 2, Fr, T)

        # Normalize freq branch
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)
        x = (x - mean) / std

        # Normalize time branch
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        xt = (xt - meant) / stdt

        saved = []
        saved_t = []
        lengths = []
        lengths_t = []

        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)

        if m.crosstransformer:
            x, xt = m.crosstransformer(x, xt)

        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip_t = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip_t, length_t)

        # Unnormalize & invert freq branch
        S = len(m.sources)
        x = x.reshape(B, S, C * 2, Fr, T)
        x = x * std[:, None] + mean[:, None]
        x_ri = x.reshape(B, S, C, 2, Fr, T)
        x_pad = F.pad(x_ri, (2, 2), mode="constant", value=0.0)
        x_wav = self._real_ispec(x_pad, SEGMENT_SAMPLES)

        # Unnormalize time branch and sum
        xt = xt.reshape(B, S, C, SEGMENT_SAMPLES)
        xt = xt * stdt[:, None] + meant[:, None]
        return x_wav + xt


def main():
    print("Loading htdemucs_6s from PyTorch...")
    bag = get_model("htdemucs_6s")
    model = bag.models[0] if hasattr(bag, "models") else bag
    model.eval().cpu()
    print("Stem order:", getattr(model, "sources", "unknown"))

    wrapper = HTDemucs6sCoreML(model).eval()
    example = torch.zeros(1, 2, SEGMENT_SAMPLES, dtype=torch.float32)

    print("Running PyTorch sanity forward pass...")
    with torch.no_grad():
        out = wrapper(example)
    print("Output shape:", tuple(out.shape))

    print("Tracing model...")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, check_trace=False)

    print("Converting to CoreML (.mlpackage, FP16)...")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=example.shape, dtype=float)],
        outputs=[ct.TensorType(name="stems", dtype=float)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.iOS16,
    )

    out_path = "separator-6s.mlpackage"
    mlmodel.save(out_path)
    print(f"Saved {out_path}")
    print("Spec inputs :", [(i.name, str(i.type)) for i in mlmodel.get_spec().description.input])
    print("Spec outputs:", [(o.name, str(o.type)) for o in mlmodel.get_spec().description.output])


if __name__ == "__main__":
    main()
