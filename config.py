from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    work: Path = Path("/kaggle/working")
    icefall: Path = Path("/kaggle/working/icefall")
    vivos: Path = Path("/kaggle/working/vivos")
    data: Path = Path("/kaggle/working/data")
    lang: Path = Path("/kaggle/working/lang")
    pretrained: Path = Path("/kaggle/working/pretrained")
    exp: Path = Path("/kaggle/working/exp")
    onnx: Path = Path("/kaggle/working/onnx")


@dataclass(frozen=True)
class Icefall:
    repo: str = "https://github.com/k2-fsa/icefall"
    commit: str = "6e15e85cd0792f89d64907dc31226f3d54ccecea"
    recipe: str = "egs/librispeech/ASR/zipformer"


@dataclass(frozen=True)
class Data:
    repo: str = "AILAB-VNUHCM/vivos"
    dev_size: int = 200
    split_seed: int = 0
    speed_perturb: tuple[float, ...] = (0.9, 1.1)
    num_mel_bins: int = 80
    num_jobs: int = 4
    min_duration: float = 1.0
    max_duration: float = 20.0


@dataclass(frozen=True)
class Tokenizer:
    model_type: str = "unigram"
    vocab_size: int = 500
    character_coverage: float = 1.0
    user_defined_symbols: tuple[str, ...] = ("<blk>", "<sos/eos>")
    unk_id: int = 2


@dataclass(frozen=True)
class Pretrained:
    url: str = (
        "https://github.com/pkufool/keyword-spotting-models/releases/download/v0.11/"
        "icefall-kws-zipformer-wenetspeech-20240219.tar.gz"
    )
    checkpoint: str = "icefall-kws-zipformer-wenetspeech-20240219/exp/pretrained.pt"
    modules: tuple[str, ...] = ("encoder_embed", "encoder")


@dataclass(frozen=True)
class Model:
    feature_dim: int = 80
    output_downsampling_factor: int = 2
    downsampling_factor: tuple[int, ...] = (1, 2, 4, 8, 4, 2)
    num_encoder_layers: tuple[int, ...] = (1, 1, 1, 1, 1, 1)
    encoder_dim: tuple[int, ...] = (128, 128, 128, 128, 128, 128)
    encoder_unmasked_dim: tuple[int, ...] = (128, 128, 128, 128, 128, 128)
    feedforward_dim: tuple[int, ...] = (192, 192, 192, 192, 192, 192)
    num_heads: tuple[int, ...] = (4, 4, 4, 8, 4, 4)
    query_head_dim: int = 32
    value_head_dim: int = 12
    pos_head_dim: int = 4
    pos_dim: int = 48
    cnn_module_kernel: tuple[int, ...] = (31, 31, 15, 15, 15, 31)
    causal: bool = True
    chunk_size: tuple[int, ...] = (16, 32, 64, -1)
    left_context_frames: tuple[int, ...] = (64, 128, 256, -1)
    dropout: tuple[tuple[float, float], ...] = ((0.0, 0.3), (20000.0, 0.1))
    warmup_batches: float = 4000.0
    decoder_dim: int = 320
    joiner_dim: int = 320
    context_size: int = 2


@dataclass(frozen=True)
class Train:
    device: str = "cuda"
    seed: int = 42
    epochs: int = 30
    max_duration: float = 1000.0
    num_buckets: int = 30
    num_workers: int = 2
    use_fp16: bool = True
    base_lr: float = 0.045
    lr_batches: float = 7500.0
    lr_epochs: float = 3.5
    warmup_start: float = 0.1
    clipping_scale: float = 2.0
    ref_duration: float = 600.0
    prune_range: int = 5
    lm_scale: float = 0.25
    am_scale: float = 0.0
    simple_loss_scale: float = 0.5
    warm_step: int = 2000
    average_period: int = 200
    log_interval: int = 50
    time_warp_factor: int = 80
    num_frame_masks: int = 10
    features_mask_size: int = 27
    num_feature_masks: int = 2
    frames_mask_size: int = 100


@dataclass(frozen=True)
class Export:
    epoch: int = 30
    avg: int = 5
    chunk_size: int = 16
    left_context_frames: int = 128


@dataclass(frozen=True)
class Kws:
    keyword: str = "QUẢN GIA ƠI"
    keywords_score: float = 1.0
    thresholds: tuple[float, ...] = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
    num_trailing_blanks: int = 1
    max_active_paths: int = 4
    num_threads: int = 2
    tail_padding: float = 0.66
    decode_batch: int = 32


PATHS = Paths()
ICEFALL = Icefall()
DATA = Data()
TOKENIZER = Tokenizer()
PRETRAINED = Pretrained()
MODEL = Model()
TRAIN = Train()
EXPORT = Export()
KWS = Kws()
