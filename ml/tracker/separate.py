"""Splits a recording of a concerto into the piano and the orchestra.

Writes mix.wav, piano.wav and orchestra.wav to a folder. On an Intel graphics chip this takes a bit less
than the duration of the recording, on the processor about three times as long. When it is stopped, the
same command continues where it was.

The separation model (BS-RoFormer SW, six instruments) was trained by others. It is downloaded
once. Its licence is unclear and possibly non-commercial, so it cannot be part of a product as it is."""

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import soundfile
import torch

from tracker.data import ROOT

RATE = 44100
CHUNK = 12 * RATE
OVERLAP = RATE
PIANO = 5
WINDOW, WINDOW_HOP = 2048, 512
"""Of the spectra that the separation model works on."""

MODEL = ROOT / "data" / "models" / "separation" / "BS-Rofo-SW-Fixed.ckpt"
CONVERTED = MODEL.with_name("piano-gpu.xml")
SOURCE = "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt"
CHECKSUM = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"


def read_stereo(path: Path) -> np.ndarray:
    """Any recording as samples x 2 at RATE."""
    sound, rate = soundfile.read(path, dtype="float32", always_2d=True)
    sound = sound[:, [0, -1]]
    return sound if rate == RATE else resample(sound, RATE / rate)


def resample(sound: np.ndarray, ratio: float) -> np.ndarray:
    """[ratio] times as many samples for the same sound. Played at the old rate, it is lower and slower."""
    size = round(len(sound) * ratio)
    spectrum = np.fft.rfft(sound, axis=0)[: size // 2 + 1]
    return (np.fft.irfft(spectrum, size, axis=0) * size / len(sound)).astype(np.float32)


def write(path: Path, sound: np.ndarray):
    """A 16-bit WAV that appears only when it is complete."""
    unfinished = path.with_suffix(".unfinished")
    soundfile.write(unfinished, np.clip(sound, -1, 1), RATE, subtype="PCM_16", format="WAV")
    unfinished.replace(path)


def download():
    print("status Downloading the separation model (700 MB)", flush=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    unfinished = MODEL.with_suffix(".unfinished")
    urllib.request.urlretrieve(SOURCE, unfinished)
    with open(unfinished, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != CHECKSUM:
            raise SystemExit("The downloaded separation model is not the expected file")
    unfinished.replace(MODEL)


class Turning(torch.nn.Module):
    """The position code of the attention layers, in operations that OpenVINO can convert."""

    def __init__(self, frequencies: torch.Tensor, longest: int = 1100):
        super().__init__()
        angle = torch.arange(longest)[:, None] * frequencies.detach()[None]
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def rotate_queries_or_keys(self, x: torch.Tensor) -> torch.Tensor:
        cos, sin = self.cos[: x.shape[2]], self.sin[: x.shape[2]]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack([even * cos - odd * sin, odd * cos + even * sin], -1).flatten(-2)


class PianoMask(torch.nn.Module):
    """BS-RoFormer without the conversion from sound to spectra and back, and for the piano only.

    From batch x steps x values to a mask of the same shape. The values are the real and imaginary
    part, of both channels, of every frequency."""

    def __init__(self):
        super().__init__()
        from bs_roformer import BSRoformer
        from bs_roformer.bs_roformer import Attention

        model = BSRoformer(dim=256, depth=12, stereo=True, num_stems=6, time_transformer_depth=1,
                           freq_transformer_depth=1, mask_estimator_depth=2)
        model.load_state_dict(torch.load(MODEL, weights_only=True, map_location="cpu"))
        for part in model.modules():
            if isinstance(part, Attention):
                part.rotary_embed = Turning(part.rotary_embed.freqs)
                part.attend = Attend()
        self.split, self.layers, self.norm = model.band_split, model.layers, model.final_norm
        self.estimate = model.mask_estimators[PIANO]

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        x = self.split(spectra)
        batch, steps, bands, size = x.shape
        for over_time, over_bands in self.layers:
            x = over_time(x.transpose(1, 2).reshape(batch * bands, steps, size))[0]
            x = x.reshape(batch, bands, steps, size).transpose(1, 2)
            x = over_bands(x.reshape(batch * steps, bands, size))[0].reshape(batch, steps, bands, size)
        return self.estimate(self.norm(x))


class Attend(torch.nn.Module):
    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)


@torch.no_grad()
def convert():
    """Prepares the model for the graphics chip, once."""
    import openvino

    print("status Preparing the separation model for the graphics chip", flush=True)
    example = torch.zeros(1, CHUNK // WINDOW_HOP + 1, (WINDOW // 2 + 1) * 4)
    program = torch.export.export(PianoMask().eval(), (example,), strict=False)
    openvino.save_model(openvino.convert_model(program), CONVERTED.with_name("unfinished.xml"), compress_to_fp16=True)
    CONVERTED.with_name("unfinished.bin").replace(CONVERTED.with_suffix(".bin"))
    CONVERTED.with_name("unfinished.xml").replace(CONVERTED)


def mask_estimator():
    """On the graphics chip if it is one that OpenVINO knows, otherwise on the processor."""
    if not MODEL.exists():
        download()
    try:
        import openvino

        core = openvino.Core()
        if "GPU" in core.available_devices:
            if not CONVERTED.exists():
                convert()
            print("status Loading the separation model", flush=True)
            compiled = core.compile_model(CONVERTED, "GPU", {"CACHE_DIR": str(MODEL.parent / "cache")})
            return lambda spectra: torch.from_numpy(compiled(spectra.numpy())[0].copy())
    except Exception as problem:
        print(f"status Without the graphics chip, because: {str(problem).splitlines()[0]}", flush=True)
    return PianoMask().eval()


def load_model():
    """Takes 1 x 2 x CHUNK samples and returns the piano in them."""
    estimate = mask_estimator()
    window = torch.hann_window(WINDOW)

    def separate(sound: torch.Tensor) -> torch.Tensor:
        spectra = torch.stft(sound[0], WINDOW, WINDOW_HOP, window=window, return_complex=True)
        values = torch.view_as_real(spectra).permute(2, 1, 0, 3)
        mask = estimate(values.reshape(1, len(values), -1).contiguous()).reshape(values.shape)
        piano = spectra * torch.view_as_complex(mask.contiguous()).permute(2, 1, 0)
        return torch.istft(piano, WINDOW, WINDOW_HOP, window=window, length=sound.shape[2])[None]

    return separate


@torch.no_grad()
def piano_of(mix: np.ndarray, model, unfinished: Path) -> np.ndarray:
    """Chunk by chunk, with a short crossfade. Finished chunks are kept in the [unfinished] file."""
    step = CHUNK - OVERLAP
    chunks = max(1, int(np.ceil((len(mix) - OVERLAP) / step)))
    size = CHUNK * 2 * 4
    done = unfinished.stat().st_size // size if unfinished.exists() else 0
    with open(unfinished, "ab") as file:
        file.truncate(done * size)
        for i in range(done, chunks):
            part = mix[i * step : i * step + CHUNK]
            part = np.pad(part, ((0, CHUNK - len(part)), (0, 0)))
            found = model(torch.from_numpy(part.T.copy())[None]).reshape(2, -1).numpy().T
            file.write(np.pad(found, ((0, CHUNK - len(found)), (0, 0))).astype("<f4").tobytes())
            file.flush()
            print(f"progress {(i + 1) / chunks:.3f}", flush=True)
    piano = np.zeros((chunks * step + OVERLAP, 2), np.float32)
    fade = np.linspace(0, 1, OVERLAP, dtype=np.float32)[:, None]
    found = np.memmap(unfinished, "<f4", "r", shape=(chunks, CHUNK, 2))
    for i in range(chunks):
        part = np.array(found[i])
        if i > 0:
            part[:OVERLAP] *= fade
        if i < chunks - 1:
            part[-OVERLAP:] *= 1 - fade
        piano[i * step : i * step + CHUNK] += part
    del found
    return piano[: len(mix)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    if (options.folder / "piano.wav").exists():
        print("done", flush=True)
        return
    options.folder.mkdir(parents=True, exist_ok=True)
    mix_file = options.folder / "mix.wav"
    if not mix_file.exists():
        write(mix_file, read_stereo(options.recording))
    mix = read_stereo(mix_file)
    unfinished = options.folder / "piano.part"
    piano = piano_of(mix, load_model(), unfinished)
    write(options.folder / "orchestra.wav", mix - piano)
    write(options.folder / "piano.wav", piano)
    unfinished.unlink()
    print("done", flush=True)


if __name__ == "__main__":
    main()
