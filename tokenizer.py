import sentencepiece as spm

from config import KWS, PATHS, TOKENIZER


def train():
    PATHS.lang.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(PATHS.data / "train.txt"),
        model_prefix=str(PATHS.lang / "bpe"),
        model_type=TOKENIZER.model_type,
        vocab_size=TOKENIZER.vocab_size,
        character_coverage=TOKENIZER.character_coverage,
        user_defined_symbols=list(TOKENIZER.user_defined_symbols),
        unk_id=TOKENIZER.unk_id,
        bos_id=-1,
        eos_id=-1,
        input_sentence_size=100000000,
    )


def write_tokens(sp):
    with open(PATHS.lang / "tokens.txt", "w", encoding="utf-8") as tokens:
        for index in range(sp.vocab_size()):
            tokens.write(f"{sp.id_to_piece(index)} {index}\n")


def main():
    train()
    sp = spm.SentencePieceProcessor(model_file=str(PATHS.lang / "bpe.model"))
    write_tokens(sp)
    print(f"bộ từ vựng: {sp.vocab_size()} mảnh")
    print(f"{KWS.keyword}: {' '.join(sp.encode(KWS.keyword, out_type=str))}")


if __name__ == "__main__":
    main()
