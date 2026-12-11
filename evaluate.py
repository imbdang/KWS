import json

import numpy as np
import sherpa_onnx
import soundfile as sf

from config import KWS, PATHS
from data import clean


def model_files():
    return {
        "tokens": str(PATHS.onnx / "tokens.txt"),
        "encoder": str(PATHS.onnx / "encoder.int8.onnx"),
        "decoder": str(PATHS.onnx / "decoder.onnx"),
        "joiner": str(PATHS.onnx / "joiner.int8.onnx"),
    }


def read_tests():
    with open(PATHS.data / "test.tsv", encoding="utf-8") as tsv:
        return [line.rstrip("\n").split("\t") for line in tsv]


def load(path):
    audio, rate = sf.read(path, dtype="float32")
    return audio, rate


def feed(stream, audio, rate):
    stream.accept_waveform(rate, audio)
    stream.accept_waveform(rate, np.zeros(int(KWS.tail_padding * rate), dtype=np.float32))
    stream.input_finished()


def decode_batch(recognizer, clips):
    streams = []
    for audio, rate in clips:
        stream = recognizer.create_stream()
        feed(stream, audio, rate)
        streams.append(stream)
    ready = [stream for stream in streams if recognizer.is_ready(stream)]
    while ready:
        recognizer.decode_streams(ready)
        ready = [stream for stream in streams if recognizer.is_ready(stream)]
    return [clean(recognizer.get_result(stream)) for stream in streams]


def recognize(clips):
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        **model_files(), num_threads=KWS.num_threads, decoding_method="greedy_search"
    )
    texts = []
    for start in range(0, len(clips), KWS.decode_batch):
        texts.extend(decode_batch(recognizer, clips[start : start + KWS.decode_batch]))
    return texts


def errors(reference, hypothesis):
    ref, hyp = reference.split(), hypothesis.split()
    row = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        previous, row[0] = row[0], i
        for j in range(1, len(hyp) + 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ref[i - 1] != hyp[j - 1]))
    return row[len(hyp)], len(ref)


def word_error_rate(tests, hypotheses):
    wrong = words = 0
    with open(PATHS.exp / "test_errors.txt", "w", encoding="utf-8") as report:
        for (_, reference), hypothesis in zip(tests, hypotheses):
            wrong_words, total = errors(reference, hypothesis)
            wrong += wrong_words
            words += total
            report.write(f"{wrong_words}\t{reference}\t{hypothesis}\n")
    return 100 * wrong / words


def write_keywords():
    tokens = sherpa_onnx.text2token(
        [KWS.keyword],
        tokens=str(PATHS.onnx / "tokens.txt"),
        tokens_type="bpe",
        bpe_model=str(PATHS.onnx / "bpe.model"),
    )[0]
    line = " ".join(tokens) + " @" + KWS.keyword.replace(" ", "_")
    path = PATHS.onnx / "keywords.txt"
    path.write_text(line + "\n", encoding="utf-8")
    print("từ khoá:", line)
    return path


def count_wakes(clips, keywords, threshold):
    spotter = sherpa_onnx.KeywordSpotter(
        **model_files(),
        keywords_file=str(keywords),
        num_threads=KWS.num_threads,
        max_active_paths=KWS.max_active_paths,
        keywords_score=KWS.keywords_score,
        keywords_threshold=threshold,
        num_trailing_blanks=KWS.num_trailing_blanks,
    )
    hits = 0
    for audio, rate in clips:
        stream = spotter.create_stream()
        feed(stream, audio, rate)
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            if spotter.get_result(stream):
                hits += 1
                spotter.reset_stream(stream)
    return hits


def main():
    tests = read_tests()
    clips = [load(path) for path, _ in tests]
    hours = sum(len(audio) / rate for audio, rate in clips) / 3600
    wer = word_error_rate(tests, recognize(clips))
    print(f"lỗi chữ VIVOS test: {wer:.2f}% ({len(clips)} câu, {hours:.2f} giờ)")
    keywords = write_keywords()
    wakes = {}
    for threshold in KWS.thresholds:
        wakes[threshold] = count_wakes(clips, keywords, threshold) / hours
        print(f"ngưỡng {threshold:.2f}: tự thức {wakes[threshold]:.2f} lần/giờ", flush=True)
    result = {
        "wer": round(wer, 2),
        "false_wakes_per_hour": {str(threshold): round(value, 2) for threshold, value in wakes.items()},
        "test_hours": round(hours, 3),
    }
    (PATHS.exp / "evaluate.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("đã ghi", PATHS.exp / "evaluate.json")


if __name__ == "__main__":
    main()
