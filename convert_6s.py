import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import ops as ct_torch_ops
from demucs.pretrained import get_model

SEGMENT_SAMPLES = 343980
NFFT = 4096
HOP_LENGTH = 1024
STEM_COUNT = 6
OUTPUT_MLPACKAGE = "separator-6s.mlpackage"


class RealSTFT(nn.Module):
    """Pure Conv1d STFT matching torch.stft(center=True, normalized=True, hann_window)."""

    def __init__(self, n_fft: int = NFFT, hop_length: int = HOP_LENGTH):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1

        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
        n = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(self.n_freqs, dtype=torch.float32)[:, None]
        angle = 2.0 * math.pi * k * n / n_fft
        scale = 1.0 / math.sqrt(n_fft)

        cos_kernel = (torch.cos(angle) * win * scale).unsqueeze(1)
        sin_kernel = (-torch.sin(angle) * win * scale).unsqueeze(1)
        self.register_buffer("cos_kernel", cos_kernel)
        self.register_buffer("sin_kernel", sin_kernel)

    def forward(self, x: torch.Tensor):
        # x: (B, L)
        pad = self.n_fft // 2
        x_pad = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect")
        real = F.conv1d(x_pad, self.cos_kernel, stride=self.hop_length)
        imag = F.conv1d(x_pad, self.sin_kernel, stride=self.hop_length)
        return real, imag


class RealISTFT(nn.Module):
    """Pure ConvTranspose1d iSTFT matching torch.istft(center=True, normalized=True, hann_window)."""

    def __init__(self, n_fft: int = NFFT, hop_length: int = HOP_LENGTH, num_frames: int = 340):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1

        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
        n = torch.arange(n_fft, dtype=torch.float32)
        k = torch.arange(self.n_freqs, dtype=torch.float32)[:, None]
        angle = 2.0 * math.pi * k * n / n_fft

        # Double interior frequency bins to account for conjugate symmetry
        mult = torch.full((self.n_freqs, 1), 2.0, dtype=torch.float32)
        mult[0, 0] = 1.0
        mult[-1, 0] = 1.0
        scale = math.sqrt(n_fft) / n_fft

        cos_kernel = (torch.cos(angle) * win * mult * scale).unsqueeze(1)
        sin_kernel = (-torch.sin(angle) * win * mult * scale).unsqueeze(1)
        self.register_buffer("cos_kernel", cos_kernel)
        self.register_buffer("sin_kernel", sin_kernel)

        # Precompute exact window-squared overlap-add envelope
        ones = torch.ones(1, 1, num_frames, dtype=torch.float32)
        win_sq = (win * win).view(1, 1, n_fft)
        env = F.conv_transpose1d(ones, win_sq, stride=hop_length)
        self.register_buffer("inv_env", 1.0 / env.clamp(min=1e-8))

    def forward(self, real: torch.Tensor, imag: torch.Tensor):
        # real, imag: (B, F, T)
        out_r = F.conv_transpose1d(real, self.cos_kernel, stride=self.hop_length)
        out_i = F.conv_transpose1d(imag, self.sin_kernel, stride=self.hop_length)
        out = (out_r + out_i) * self.inv_env
        pad = self.n_fft // 2
        return out[:, 0, pad:-pad]


class HTDemucs6sCoreML(nn.Module):
    """Static-shape, complex-free wrapper around Demucs htdemucs_6s."""

    def __init__(self, demucs_model):
        super().__init__()
        self.m = demucs_model
        self.m.eval()
        self.channels = int(self.m.audio_channels)
        self.sources = len(self.m.sources)
        self.nfft = int(self.m.nfft)
        self.hop_length = int(self.m.hop_length)
        self.pad = self.hop_length // 2 * 3
        self.le = int(math.ceil(SEGMENT_SAMPLES / self.hop_length))
        self.pad_right = self.pad + self.le * self.hop_length - SEGMENT_SAMPLES
        self.stft = RealSTFT(self.nfft, self.hop_length)
        self.istft = RealISTFT(self.nfft, self.hop_length, num_frames=self.le + 4)

    def _spec(self, x: torch.Tensor):
        # x: (B, C, L)
        x_pad = F.pad(x, (self.pad, self.pad_right))
        b, c, l_pad = x_pad.shape
        x_flat = x_pad.reshape(b * c, l_pad)
        r, i = self.stft(x_flat)
        # Drop Nyquist bin and trim center frames to match Demucs _spec
        r = r[:, :-1, 2 : 2 + self.le].reshape(b, c, self.nfft // 2, self.le)
        i = i[:, :-1, 2 : 2 + self.le].reshape(b, c, self.nfft // 2, self.le)
        return r, i

    def _ispec(self, r: torch.Tensor, i: torch.Tensor):
        # r, i: (B, S, C, F, T)
        b, s, c, f, t = r.shape
        r_flat = r.reshape(b * s * c, f, t)
        i_flat = i.reshape(b * s * c, f, t)
        # Restore Nyquist bin and 2 frames on each side
        r_pad = F.pad(r_flat, (2, 2, 0, 1))
        i_pad = F.pad(i_flat, (2, 2, 0, 1))
        wav = self.istft(r_pad, i_pad)
        return wav[:, self.pad : self.pad + SEGMENT_SAMPLES].reshape(b, s, c, SEGMENT_SAMPLES)

    def forward(self, mix: torch.Tensor):
        # mix: (1, 2, 343980)
        b = mix.shape[0]

        # Frequency branch (CAC mode: real/imag interleaved as channels)
        z_r, z_i = self._spec(mix)
        x = torch.stack([z_r, z_i], dim=2).reshape(b, self.channels * 2, self.nfft // 2, self.le)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)

        # Time branch
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved = []
        saved_t = []
        lengths = []
        lengths_t = []

        for idx, encode in enumerate(self.m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(self.m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = self.m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and self.m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = self.m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + self.m.freq_emb_scale * emb
            saved.append(x)

        if self.m.crosstransformer:
            x, xt = self.m.crosstransformer(x, xt)

        for idx, decode in enumerate(self.m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = self.m.depth - len(self.m.tdecoder)
            if idx >= offset:
                tdec = self.m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip_t = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip_t, length_t)

        # Reshape and denormalize frequency output
        f_bins = self.nfft // 2
        x = x.reshape(b, self.sources, self.channels * 2, f_bins, self.le)
        x = x * std[:, None] + mean[:, None]
        x = x.reshape(b, self.sources, self.channels, 2, f_bins, self.le)
        out_r = x[:, :, :, 0, :, :]
        out_i = x[:, :, :, 1, :, :]
        freq_wav = self._ispec(out_r, out_i)

        # Reshape and denormalize time output
        xt = xt.reshape(b, self.sources, self.channels, SEGMENT_SAMPLES)
        xt = xt * stdt[:, None] + meant[:, None]

        return xt + freq_wav


def disable_mha_fastpath(model: nn.Module):
    """Disable PyTorch native MHA fast-path so tracing emits standard CoreML-compatible ops."""
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
        torch.backends.mha.set_fastpath_enabled(False)
    for mod in model.modules():
        if hasattr(mod, "enable_nested_tensor"):
            mod.enable_nested_tensor = False


def install_coreml_cast_patch():
    """Fixes coremltools _cast crash when NumPy receives a 1-element 1D array."""
    orig_cast = ct_torch_ops._cast

    def safe_cast(context, node, dtype, dtype_name):
        inputs = ct_torch_ops._get_inputs(context, node, expected=1)
        x = inputs[0]
        if x.val is not None:
            val = x.val
            if isinstance(val, np.ndarray):
                if val.size == 1:
                    val = val.item()
                else:
                    print(f"[DEBUG] Non-scalar _cast node: {node}", flush=True)
                    print(f"[DEBUG] x.val shape={val.shape}, val={val}", flush=True)
            res = mb.const(val=dtype(val), name=node.name)
            context.add(res, node.name)
            return
        return orig_cast(context, node, dtype, dtype_name)

    ct_torch_ops._cast = safe_cast


def main():
    disable_mha_fastpath(nn.Identity())

    print("Loading htdemucs_6s from PyTorch...", flush=True)
    bag = get_model("htdemucs_6s")
    base_model = bag.models[0] if hasattr(bag, "models") else bag
    base_model.eval()
    disable_mha_fastpath(base_model)
    print(f"Stem order: {list(base_model.sources)}", flush=True)

    wrapper = HTDemucs6sCoreML(base_model)
    wrapper.eval()
    disable_mha_fastpath(wrapper)

    example = torch.zeros(1, 2, SEGMENT_SAMPLES, dtype=torch.float32)

    print("Running PyTorch sanity forward pass...", flush=True)
    with torch.no_grad():
        out = wrapper(example)
    print(f"Output shape: {tuple(out.shape)}", flush=True)

    print("Tracing model...", flush=True)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, check_trace=False)

    install_coreml_cast_patch()

    print("Converting to CoreML (.mlpackage, FP16)...", flush=True)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=(1, 2, SEGMENT_SAMPLES), dtype=np.float32)],
        outputs=[ct.TensorType(name="stems")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
    )

    mlmodel.short_description = "HTDemucs 6-stem audio separator (FP16 CoreML)"
    mlmodel.save(OUTPUT_MLPACKAGE)
    print(f"Saved {OUTPUT_MLPACKAGE}", flush=True)

    spec = mlmodel.get_spec()
    print("Inputs:", [(i.name, i.type) for i in spec.description.input], flush=True)
    print("Outputs:", [(o.name, o.type) for o in spec.description.output], flush=True)


if __name__ == "__main__":
    main()
