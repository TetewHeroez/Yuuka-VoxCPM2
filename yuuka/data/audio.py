"""Shared native decoding, PCM preparation and atomic inventory writes."""
import csv,math,wave
from pathlib import Path
from tempfile import NamedTemporaryFile
SAMPLE_RATE = 16_000
SILENCE_DBFS = -50

def write_text(path, write):
    """Publish a complete CSV or JSON file even if a write is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8", newline="", delete=False
    ) as handle:
        temp_path = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temp_path.replace(path)
        finally:
            handle.close()
            temp_path.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    write_text(path, write)


def read_csv(path, required_fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required_fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} is missing required columns: {', '.join(required_fields)}")
        rows = []
        for row in reader:
            if None in row or any(row[field] is None for field in required_fields):
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            rows.append(row)
        return rows


def write_wave(path, mono):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        with wave.open(str(temp_path), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            output.writeframes(mono.astype("<i2", copy=False).tobytes())
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def scan_audio(path, destination):
    import av
    import numpy as np

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream")
        stream = container.streams.audio[0]
        rate = stream.sample_rate
        channels = stream.channels
        codec = stream.codec_context.name
        native_format = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=rate)
        model_format = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        native_frames = []
        model_frames = []
        for decoded in container.decode(stream):
            native_frames.extend(frame.to_ndarray() for frame in native_format.resample(decoded))
            model_frames.extend(frame.to_ndarray().ravel() for frame in model_format.resample(decoded))
        native_frames.extend(frame.to_ndarray() for frame in native_format.resample(None))
        model_frames.extend(frame.to_ndarray().ravel() for frame in model_format.resample(None))
    if not native_frames or not model_frames:
        raise ValueError("Audio stream has no decoded samples")

    samples = np.concatenate(native_frames, axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("Audio has non-finite samples")
    converted = np.concatenate(model_frames)
    duration = samples.shape[1] / rate
    power = np.mean(np.square(samples), axis=0)
    starts = np.arange(0, power.size, max(1, rate // 50))
    lengths = np.diff(starts, append=power.size)
    rms = np.sqrt(np.add.reduceat(power, starts) / lengths)
    quiet = rms < 10 ** (SILENCE_DBFS / 20)
    active = np.flatnonzero(~quiet)
    active_start = starts[active[0]] if active.size else power.size
    active_end = starts[active[-1]] + lengths[active[-1]] if active.size else 0
    near_full_scale = 100 * np.mean(np.abs(samples) >= 0.999)

    def dbfs(value):
        return round(20 * math.log10(max(1e-6, float(value))), 2)

    flags = []
    if duration < 1:
        flags.append("under_1s")
    if duration > 30:
        flags.append("over_30s")
    if not active.size:
        flags.append("all_quiet")
    elif (power.size - active_end) / rate > 0.5:
        flags.append("trailing_quiet_over_0.5s")
    if near_full_scale:
        flags.append("near_full_scale")

    write_wave(destination, converted)
    return {
        "codec": codec, "source_sample_rate": rate, "source_channels": channels,
        "duration": round(duration, 6), "peak_dbfs": dbfs(np.max(np.abs(samples))),
        "near_full_scale_pct": round(float(near_full_scale), 6),
        "frame_rms_p10_dbfs": dbfs(np.percentile(rms, 10)),
        "quiet_pct": round(100 * int(lengths[quiet].sum()) / power.size, 3),
        "leading_quiet_s": round(active_start / rate, 3),
        "trailing_quiet_s": round((power.size - active_end) / rate, 3),
        "processed_duration": round(converted.size / SAMPLE_RATE, 6),
        "flags": ";".join(flags),
    }



def native(r,master,root):
    import soundfile as sf
    if r['source']=='game':
        p=root/'data'/r['original']['source'];x,sr=sf.read(p,dtype='float32',always_2d=True)
    else:
        sr=master.samplerate;start=round(float(r['original']['start'])*sr);end=round(float(r['original']['end'])*sr)
        master.seek(start);x=master.read(end-start,dtype='float32',always_2d=True)
    return x,sr
