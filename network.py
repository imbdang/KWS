import sys

import torch

from config import ICEFALL, MODEL, PATHS, PRETRAINED

sys.path.append(str(PATHS.icefall))
sys.path.append(str(PATHS.icefall / ICEFALL.recipe))

from decoder import Decoder
from joiner import Joiner
from model import AsrModel
from scaling import ScheduledFloat
from subsampling import Conv2dSubsampling
from zipformer import Zipformer2


def dropout():
    return ScheduledFloat(*MODEL.dropout)


def encoder_embed():
    return Conv2dSubsampling(
        in_channels=MODEL.feature_dim,
        out_channels=MODEL.encoder_dim[0],
        dropout=dropout(),
    )


def encoder():
    return Zipformer2(
        output_downsampling_factor=MODEL.output_downsampling_factor,
        downsampling_factor=MODEL.downsampling_factor,
        num_encoder_layers=MODEL.num_encoder_layers,
        encoder_dim=MODEL.encoder_dim,
        encoder_unmasked_dim=MODEL.encoder_unmasked_dim,
        query_head_dim=(MODEL.query_head_dim,),
        pos_head_dim=(MODEL.pos_head_dim,),
        value_head_dim=(MODEL.value_head_dim,),
        pos_dim=MODEL.pos_dim,
        num_heads=MODEL.num_heads,
        feedforward_dim=MODEL.feedforward_dim,
        cnn_module_kernel=MODEL.cnn_module_kernel,
        dropout=dropout(),
        warmup_batches=MODEL.warmup_batches,
        causal=MODEL.causal,
        chunk_size=MODEL.chunk_size,
        left_context_frames=MODEL.left_context_frames,
    )


def decoder(vocab_size, blank_id):
    return Decoder(
        vocab_size=vocab_size,
        decoder_dim=MODEL.decoder_dim,
        blank_id=blank_id,
        context_size=MODEL.context_size,
    )


def joiner(vocab_size):
    return Joiner(
        encoder_dim=max(MODEL.encoder_dim),
        decoder_dim=MODEL.decoder_dim,
        joiner_dim=MODEL.joiner_dim,
        vocab_size=vocab_size,
    )


def build(vocab_size: int, blank_id: int) -> AsrModel:
    return AsrModel(
        encoder_embed=encoder_embed(),
        encoder=encoder(),
        decoder=decoder(vocab_size, blank_id),
        joiner=joiner(vocab_size),
        attention_decoder=None,
        encoder_dim=max(MODEL.encoder_dim),
        decoder_dim=MODEL.decoder_dim,
        vocab_size=vocab_size,
        use_transducer=True,
        use_ctc=False,
        use_attention_decoder=False,
    )


def load_pretrained(model) -> None:
    path = PATHS.pretrained / PRETRAINED.checkpoint
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    picked = {key: value for key, value in state.items() if key.split(".")[0] in PRETRAINED.modules}
    missing, unexpected = model.load_state_dict(picked, strict=False)
    assert not unexpected, unexpected
    missed = [key for key in missing if key.split(".")[0] in PRETRAINED.modules]
    assert not missed, missed
    count = sum(value.numel() for value in picked.values())
    print(f"nạp {count} tham số từ {path.name} ({', '.join(PRETRAINED.modules)})", flush=True)
