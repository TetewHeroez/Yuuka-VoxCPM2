"""Extract aligned ASMR clips, measure them, and write gain-matched WAV copies."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import wave

import numpy as np

from yuuka.data.alignment import read_native_audio


RATE = 48_000
MODEL_RATE = 16_000
SOURCE_NAMES = ("old", "new")
EXPERIMENT = Path("experiments/audio_source_comparison")
BANDS = ((80, 300), (300, 4_000), (4_000, 8_000), (8_000, 12_000),
         (12_000, 16_000), (16_000, 20_000), (20_000, 22_050))
R128_PREFIX = "lavfi.r128."


def source_info(path):
    import av
    with av.open(str(path)) as container:
        stream, = container.streams.audio
        if stream.layout.name != "stereo":
            raise ValueError(f"Expected stereo audio in {path}")
        info = {
            "path": path.as_posix(),
            "codec": stream.codec_context.name,
            "stream_bitrate_bps": stream.bit_rate,
            "sample_rate_hz": stream.sample_rate,
            "channels": stream.channels,
            "duration_s": float(stream.duration * stream.time_base),
        }
    with path.open("rb") as source:
        info["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    return info


def read_padded_clip(path, start, frames, source):
    """Add context on both sides to avoid filter transients when resampling."""
    rate = source["sample_rate_hz"]
    first = round(start * rate)
    count = round(frames * rate / RATE)
    padding = rate // 10
    begin = max(0, first - padding)
    end = min(round(source["duration_s"] * rate), first + count + padding)
    if first + count > end:
        raise ValueError(f"Clip extends past {path}")
    samples, _, _ = read_native_audio(path, begin / rate, end / rate)
    if not np.isfinite(samples).all():
        raise ValueError(f"Non-finite samples in {path}")
    return samples, first - begin, count


def audio_frame(samples, rate):
    import av
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples), format="fltp", layout="stereo")
    frame.sample_rate = rate
    frame.time_base = Fraction(1, rate)
    frame.pts = 0
    return frame


def comparison_samples(padded, offset, frames, rate):
    import av
    if rate == RATE:
        return padded[:, offset:offset + frames]
    converter = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
    resampled = converter.resample(audio_frame(padded, rate)) + converter.resample(None)
    samples = np.concatenate([frame.to_ndarray() for frame in resampled], axis=1)
    start = round(offset * RATE / rate)
    return samples[:, start:start + frames]


def dbfs(value):
    """Return null for zero amplitude instead of a non-JSON infinity."""
    return 20 * math.log10(value) if value > 0 else None


def dbfs_power(value):
    return dbfs(math.sqrt(value))


def r128(samples):
    import av
    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=RATE, format="fltp", layout="stereo", time_base=Fraction(1, RATE))
    meter = graph.add("ebur128", "metadata=1:peak=sample+true")
    sink = graph.add("abuffersink")
    source.link_to(meter)
    meter.link_to(sink)
    graph.configure()
    graph.push(audio_frame(samples, RATE))
    graph.push(None)
    metadata = None
    while True:
        try:
            frame = graph.pull()
        except av.error.EOFError:
            break
        if R128_PREFIX + "I" in frame.metadata:
            metadata = frame.metadata
    if not metadata:
        raise ValueError("FFmpeg ebur128 produced no measurements")
    loudness = float(metadata[R128_PREFIX + "I"])
    true_peak = dbfs(float(metadata[R128_PREFIX + "true_peak"]))
    if loudness <= -70 or true_peak is None:
        raise ValueError("Clip has insufficient audible signal for integrated loudness matching")
    return loudness, true_peak


def native_peaks(samples):
    absolute = np.abs(samples)
    near_scale = absolute >= 0.999
    # A run is just a diagnostic indicator, even when AAC reconstructs samples above full scale.
    max_run = 0
    for channel in near_scale:
        points = np.flatnonzero(np.diff(np.concatenate(([False], channel, [False]))))
        max_run = max(max_run, int((points[1::2] - points[::2]).max(initial=0)))
    return {
        "native_sample_peak_dbfs": dbfs(float(absolute.max())),
        "native_samples_at_or_above_full_scale": int(np.count_nonzero(absolute >= 1.0)),
        "native_samples_near_full_scale": int(np.count_nonzero(near_scale)),
        "native_longest_near_full_scale_run_samples": max_run,
    }


def shared_quiet(matched):
    block = RATE // 10
    powers = {}
    for name, samples in matched.items():
        count = samples.shape[1] // block
        powers[name] = np.square(samples[:, :count * block].reshape(2, count, block)).mean(axis=(0, 2))
    # Joint ranking picks the same moments in both sources, independent of their original levels.
    joint = np.maximum(powers["old"], powers["new"])
    quiet = np.sort(np.argsort(joint, kind="stable")[:max(1, math.ceil(joint.size * 0.1))])
    active = np.argsort(joint, kind="stable")[joint.size // 2:]
    stats = {}
    for name, power in powers.items():
        quiet_db = dbfs_power(float(power[quiet].mean()))
        active_db = dbfs_power(float(power[active].mean()))
        stats[name] = {
            "quiet_rms_dbfs": quiet_db,
            "active_to_quiet_db": active_db - quiet_db if active_db is not None and quiet_db is not None else None,
        }
    return [[index / 10, (index + 1) / 10] for index in quiet.tolist()], stats


def spectral_stats(matched):
    width = 2048
    weights = np.hanning(width).astype(np.float32)
    spectra, powers = {}, {}
    for name, samples in matched.items():
        frames = np.lib.stride_tricks.sliding_window_view(samples, width, axis=1)[:, ::width // 2, :]
        powers[name] = np.square(frames).mean(axis=(0, 2))
        fft = np.fft.rfft(frames * weights, axis=-1)
        spectrum = np.square(np.abs(fft)) / (width * np.square(weights).sum())
        spectrum[..., 1:-1] *= 2
        spectra[name] = spectrum.mean(axis=0)
    joint = np.maximum(powers["old"], powers["new"])
    active = np.argsort(joint, kind="stable")[joint.size // 2:]
    frequencies = np.fft.rfftfreq(width, d=1 / RATE)
    common = (frequencies >= BANDS[0][0]) & (frequencies <= BANDS[-1][1])
    stats = {}
    for name, spectrum in spectra.items():
        power = spectrum[active].mean(axis=0)
        cumulative = np.cumsum(power[common])
        stats[name] = {
            f"active_speech_bandwidth_{ratio}_hz": float(
                frequencies[common][np.searchsorted(cumulative, cumulative[-1] * ratio / 100)]
            )
            for ratio in (95, 99)
        }
        stats[name]["active_band_levels_dbfs"] = {
            f"{low}-{high}": dbfs_power(float(power[(frequencies >= low) & (frequencies < high)].sum()))
            for low, high in BANDS
        }
    return stats


def model_band_stats(matched, quiet_intervals):
    import av
    signals, quiet_levels = {}, {}
    for name, samples in matched.items():
        converter = av.AudioResampler(format="fltp", layout="mono", rate=MODEL_RATE)
        frames = converter.resample(audio_frame(samples, RATE)) + converter.resample(None)
        signal = np.concatenate([frame.to_ndarray().ravel() for frame in frames])
        signals[name] = signal
        quiet = np.concatenate([
            signal[round(start * MODEL_RATE):round(end * MODEL_RATE)]
            for start, end in quiet_intervals
        ])
        quiet_levels[name] = dbfs_power(float(np.square(quiet).mean()))
    correlation = float(np.corrcoef(signals["old"], signals["new"])[0, 1])
    return quiet_levels, correlation


def write_wav(path, samples):
    """Write stereo PCM24 without gain, rate or metadata changes at export."""
    limits = 2 ** 23
    integer = np.ascontiguousarray(np.rint(samples.T * limits), dtype="<i4")
    if int(integer.min()) < -limits or int(integer.max()) >= limits:
        raise ValueError(f"PCM24 range exceeded in {path.name}")
    packed = integer.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with wave.open(str(temporary), "wb") as output:
            output.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
            output.writeframes(packed)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def measure_pair(pair, paths, sources, experiment):
    clip_id = pair["id"]
    duration = {}
    for name in SOURCE_NAMES:
        start, end = pair[f"{name}_start"], pair[f"{name}_end"]
        if not 0 <= start < end or not math.isfinite(end):
            raise ValueError(f"Invalid {name} timestamps in {clip_id}")
        duration[name] = end - start
    if abs(duration["old"] - duration["new"]) > 0.05:
        raise ValueError(f"Aligned windows differ by more than 50 ms in {clip_id}")
    frames = round(min(duration.values()) * RATE)
    if frames < RATE:
        raise ValueError(f"Clip must be at least one second: {clip_id}")

    raw, stats = {}, {}
    for name, path in paths.items():
        padded, offset, count = read_padded_clip(path, pair[f"{name}_start"], frames, sources[name])
        rate = sources[name]["sample_rate_hz"]
        raw[name] = comparison_samples(padded, offset, frames, rate)
        if raw[name].shape != (2, frames):
            raise ValueError(f"Unexpected clip size in {clip_id} {name}")
        loudness, true_peak = r128(raw[name])
        stats[name] = {
            "raw_lufs": loudness,
            "raw_true_peak_dbtp": true_peak,
            **native_peaks(padded[:, offset:offset + count]),
        }

    # Take the quieter source as the ceiling, with at least 1 dBTP of headroom.
    target = min(
        side["raw_lufs"] + min(0.0, -1.0 - side["raw_true_peak_dbtp"])
        for side in stats.values()
    )
    matched = {}
    for name, side in stats.items():
        gain = target - side["raw_lufs"]
        matched[name] = raw[name] * np.float32(10 ** (gain / 20))
        new_lufs, new_true_peak = r128(matched[name])
        side.update(gain_db=gain, matched_lufs=new_lufs, matched_true_peak_dbtp=new_true_peak)
    difference = abs(stats["old"]["matched_lufs"] - stats["new"]["matched_lufs"])
    if difference > 0.15 or max(side["matched_true_peak_dbtp"] for side in stats.values()) > -0.9:
        raise ValueError(f"Matched levels exceeded tolerance in {clip_id}")
    quiet, quiet_stats = shared_quiet(matched)
    spectra = spectral_stats(matched)
    model_quiet, model_correlation = model_band_stats(matched, quiet)
    for name, side in stats.items():
        portable = Path("matched") / f"{clip_id}_{name}.wav"
        write_wav(experiment / portable, matched[name])
        side.update(
            quiet_stats[name], **spectra[name], model_band_quiet_rms_dbfs=model_quiet[name],
            matched_wav=portable.as_posix(),
        )
    return {
        "id": clip_id,
        "duration_s": frames / RATE,
        "old_start": pair["old_start"],
        "new_start": pair["new_start"],
        "old_end": pair["old_start"] + frames / RATE,
        "new_end": pair["new_start"] + frames / RATE,
        "target_lufs": target,
        "loudness_difference_lu": difference,
        "quiet_intervals_relative_s": quiet,
        "model_band_waveform_correlation": model_correlation,
        **stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("data/raw/asmr/Yuuka_ASMR.m4a"))
    parser.add_argument("--new", type=Path, default=Path("data/raw/asmr/Yuuka_ASMR_BV18_p1.m4a"))
    parser.add_argument("--experiment-dir", type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    import av
    paths = {"old": args.old, "new": args.new}
    experiment = args.experiment_dir
    try:
        if args.old.resolve() == args.new.resolve():
            raise ValueError("Provide two distinct source files")
        if any(experiment.resolve().is_relative_to(path.resolve().parent) for path in paths.values()):
            raise ValueError("Write experiments outside the source directory")
        pairs = json.loads((experiment / "alignment.json").read_text(encoding="utf-8"))["pairs"]
        ids = [pair["id"] for pair in pairs]
        if not 3 <= len(ids) <= 5 or len(set(ids)) != len(ids) or not all(re.fullmatch(r"p[0-9]{2}", name) for name in ids):
            raise ValueError("Expected three to five distinct pair IDs such as p01")
        sources = {name: source_info(path) for name, path in paths.items()}
        (experiment / "matched").mkdir(parents=True, exist_ok=True)
        results = [measure_pair(pair, paths, sources, experiment) for pair in pairs]
        report = {
            "sources": sources,
            "method": {
                "sample_rate_hz": RATE,
                "wav_format": "Stereo PCM24",
                "loudness": "FFmpeg ebur128 integrated LUFS, limited by the quietest source and peak headroom. Constant gain only.",
                "peaks": "FFmpeg ebur128 estimated 4x true peak on 48 kHz copies. Native decoded sample peaks measured before resampling.",
                "quiet": "RMS on the common 10% of 100 ms blocks with the lowest maximum matched energy. Background proxy, including any faint speech or ambience.",
                "spectral": "Mean stereo Hann-windowed FFT power of the same 50% most active 2048-sample frames, with 50% overlap. Rolloff uses 80–22,050 Hz.",
                "model_band": "Quiet RMS on the same intervals and zero-lag waveform Pearson correlation after resampling the gain-matched copies to 16 kHz mono.",
            },
            "pairs": results,
        }
        (experiment / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (av.FFmpegError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"ASMR comparison failed: {error}\n")
    return 0
