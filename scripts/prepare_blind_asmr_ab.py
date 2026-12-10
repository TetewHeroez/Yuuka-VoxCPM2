"""Build a blind listening bundle from the matched ASMR WAVs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import wave


CRITERIA = {
    "clarity": "Vokal lebih jelas",
    "background": "Latar lebih bersih",
    "artifacts": "Artefak atau suara pecah lebih sedikit",
    "overall": "Pilihan untuk voice model",
}


def render_page(pair_ids):
    groups = []
    for number, pair in enumerate(pair_ids, 1):
        groups.append(f'<fieldset data-pair="{pair}"><legend>Pasangan {number}</legend>')
        for label in ("A", "B"):
            groups.append(f'<label>{label} <audio aria-label="Pasangan {number}, {label}" '
                          f'controls preload="metadata" src="{pair}_{label}.wav"></audio></label>')
        for criterion, label in CRITERIA.items():
            groups.append(f'<label>{label} <select name="{criterion}" required>'
                          '<option value="">Pilih</option><option>A</option><option>B</option>'
                          '<option value="tie">Sama</option></select></label>')
        groups.append('<label>Catatan opsional <textarea name="notes" rows="2"></textarea></label></fieldset>')
    template = Path(__file__).with_name("asmr_blind_listening.html").read_text(encoding="utf-8")
    return template.replace("<!-- pairs -->", "\n".join(groups))


def make_bundle(directory):
    matched = directory / "matched"
    pairs = sorted(matched.glob("p[0-9][0-9]_old.wav"))
    if not 3 <= len(pairs) <= 5:
        raise ValueError(f"Expected 3–5 matched WAV pairs in {matched}")
    bundle = directory / "listening_bundle"
    if bundle.exists():
        raise ValueError(f"Listening bundle already exists at {bundle}")

    rng = random.SystemRandom()
    assignments = ["old", "new"] * (len(pairs) // 2)
    if len(pairs) % 2:
        assignments.append(rng.choice(("old", "new")))
    rng.shuffle(assignments)

    with TemporaryDirectory(dir=directory, prefix=".blind_stage_") as temp:
        staged = Path(temp) / "listening_bundle"
        playback = staged / "play"
        playback.mkdir(parents=True)
        key = {}
        for old, first in zip(pairs, assignments, strict=True):
            pair = old.stem.removesuffix("_old")
            sources = {"old": old, "new": matched / f"{pair}_new.wav"}
            key[pair] = {"A": first, "B": "new" if first == "old" else "old"}
            with wave.open(str(old), "rb") as a, wave.open(str(sources["new"]), "rb") as b:
                if a.getparams() != b.getparams() or not a.getnframes():
                    raise ValueError(f"{pair}: WAV lengths and formats must match")
            for label, source in key[pair].items():
                with wave.open(str(sources[source]), "rb") as src:
                    with wave.open(str(playback / f"{pair}_{label}.wav"), "wb") as dst:
                        dst.setparams(src.getparams())
                        dst.writeframes(src.readframes(src.getnframes()))
        (playback / "index.html").write_text(render_page(key), encoding="utf-8")
        (staged / "blind_key.local.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
        staged.rename(bundle)
    print(bundle / "play" / "index.html")


def decode_ratings(directory, ratings_path):
    key_path = directory / "listening_bundle" / "blind_key.local.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    ratings = json.loads(ratings_path.read_text(encoding="utf-8-sig"))["pairs"]
    by_pair = {row["id"]: row for row in ratings}
    if len(by_pair) != len(ratings) or by_pair.keys() != key.keys():
        raise ValueError("Ratings must have one row for each pair in this listening test")

    decoded = []
    counts = {criterion: Counter() for criterion in CRITERIA}
    for pair, labels in key.items():
        row = by_pair[pair]
        result = {"id": pair, "notes": row.get("notes", "")}
        for criterion in CRITERIA:
            vote = row.get(criterion)
            if vote not in ("A", "B", "tie"):
                raise ValueError(f"{pair}: choose A, B or tie for {criterion}")
            result[criterion] = "tie" if vote == "tie" else labels[vote]
            counts[criterion][result[criterion]] += 1
        decoded.append(result)
    print(json.dumps({"counts": counts, "pairs": decoded}, ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=Path("experiments/audio_source_comparison"))
    parser.add_argument("--ratings", type=Path, help="Decode ratings after submitting the blind test")
    args = parser.parse_args()
    try:
        directory = args.experiment_dir.resolve()
        if args.ratings is None:
            make_bundle(directory)
        else:
            decode_ratings(directory, args.ratings)
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error) as error:
        parser.exit(1, f"Blind A/B: {error}\n")


if __name__ == "__main__":
    main()
