import gzip
import random
import re
import tarfile
import unicodedata

import torch
from huggingface_hub import hf_hub_download
from lhotse import (
    CutSet,
    Fbank,
    FbankConfig,
    LilcomChunkyWriter,
    Recording,
    RecordingSet,
    SupervisionSegment,
    SupervisionSet,
)

from config import DATA, PATHS

VIVOS_FILES = ("data/vivos.tar.gz", "data/prompts-train.txt.gz", "data/prompts-test.txt.gz")


def clean(text):
    text = unicodedata.normalize("NFC", text or "")
    return " ".join(re.sub(r"[^\w\s]", " ", text).upper().split())


def download():
    for name in VIVOS_FILES:
        hf_hub_download(DATA.repo, name, repo_type="dataset", local_dir=PATHS.vivos)
    if not (PATHS.vivos / "vivos").exists():
        with tarfile.open(PATHS.vivos / "data/vivos.tar.gz") as archive:
            archive.extractall(PATHS.vivos, filter="data")


def read(split):
    rows, skipped = [], 0
    with gzip.open(PATHS.vivos / f"data/prompts-{split}.txt.gz", "rt", encoding="utf-8") as prompts:
        for line in prompts:
            utterance, raw = line.strip().split(" ", 1)
            text = clean(raw)
            if not text or re.search(r"\d", text):
                skipped += 1
                continue
            path = PATHS.vivos / "vivos" / split / "waves" / utterance.split("_")[0] / f"{utterance}.wav"
            rows.append((utterance, path, text))
    print(f"vivos {split}: giữ {len(rows)}, bỏ {skipped}")
    return rows


def split_dev(rows):
    rows = list(rows)
    random.Random(DATA.split_seed).shuffle(rows)
    return rows[DATA.dev_size :], rows[: DATA.dev_size]


def write_text(rows):
    with open(PATHS.data / "train.txt", "w", encoding="utf-8") as text:
        for _, _, sentence in rows:
            text.write(f"{sentence}\n")


def write_test(rows):
    with open(PATHS.data / "test.tsv", "w", encoding="utf-8") as tsv:
        for _, path, sentence in rows:
            tsv.write(f"{path.resolve()}\t{sentence}\n")


def to_cuts(rows):
    recordings, supervisions = [], []
    for utterance, path, text in rows:
        recording = Recording.from_file(path, recording_id=utterance)
        recordings.append(recording)
        supervisions.append(
            SupervisionSegment(
                id=utterance,
                recording_id=utterance,
                start=0.0,
                duration=recording.duration,
                channel=0,
                text=text,
                language="vi",
            )
        )
    return CutSet.from_manifests(
        recordings=RecordingSet.from_recordings(recordings),
        supervisions=SupervisionSet.from_segments(supervisions),
    )


def perturbed(cuts):
    result = cuts
    for factor in DATA.speed_perturb:
        result = result + cuts.perturb_speed(factor)
    return result


def within_limits(cuts):
    return cuts.filter(lambda cut: DATA.min_duration <= cut.duration <= DATA.max_duration).to_eager()


def features(cuts, name):
    cuts = cuts.compute_and_store_features(
        extractor=Fbank(FbankConfig(num_mel_bins=DATA.num_mel_bins)),
        storage_path=PATHS.data / "fbank" / name,
        num_jobs=DATA.num_jobs,
        storage_type=LilcomChunkyWriter,
    )
    cuts.to_file(PATHS.data / f"{name}_cuts.jsonl.gz")
    hours = sum(cut.duration for cut in cuts) / 3600
    print(f"{name}: {len(cuts)} câu, {hours:.2f} giờ")


def main():
    if (PATHS.data / "train_cuts.jsonl.gz").exists() and (PATHS.data / "dev_cuts.jsonl.gz").exists():
        print("data đã có, bỏ qua")
        return
    PATHS.data.mkdir(parents=True, exist_ok=True)
    download()
    train_rows, dev_rows = split_dev(read("train"))
    write_text(train_rows)
    write_test(read("test"))
    torch.set_num_threads(1)
    features(within_limits(perturbed(to_cuts(train_rows))), "train")
    features(within_limits(to_cuts(dev_rows)), "dev")


if __name__ == "__main__":
    main()
