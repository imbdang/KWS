import os
import shutil
import subprocess
import sys

from config import EXPORT, ICEFALL, MODEL, PATHS


def joined(values):
    return ",".join(str(value) for value in values)


def model_flags():
    return [
        f"--num-encoder-layers={joined(MODEL.num_encoder_layers)}",
        f"--downsampling-factor={joined(MODEL.downsampling_factor)}",
        f"--feedforward-dim={joined(MODEL.feedforward_dim)}",
        f"--num-heads={joined(MODEL.num_heads)}",
        f"--encoder-dim={joined(MODEL.encoder_dim)}",
        f"--encoder-unmasked-dim={joined(MODEL.encoder_unmasked_dim)}",
        f"--query-head-dim={MODEL.query_head_dim}",
        f"--value-head-dim={MODEL.value_head_dim}",
        f"--pos-head-dim={MODEL.pos_head_dim}",
        f"--pos-dim={MODEL.pos_dim}",
        f"--cnn-module-kernel={joined(MODEL.cnn_module_kernel)}",
        f"--decoder-dim={MODEL.decoder_dim}",
        f"--joiner-dim={MODEL.joiner_dim}",
        f"--context-size={MODEL.context_size}",
        f"--causal={int(MODEL.causal)}",
        "--use-transducer=1",
        "--use-ctc=0",
        "--use-attention-decoder=0",
        "--use-cr-ctc=0",
    ]


def export_flags():
    return [
        f"--chunk-size={EXPORT.chunk_size}",
        f"--left-context-frames={EXPORT.left_context_frames}",
        f"--epoch={EXPORT.epoch}",
        f"--avg={EXPORT.avg}",
        "--use-averaged-model=1",
        f"--exp-dir={PATHS.exp}",
        f"--tokens={PATHS.lang / 'tokens.txt'}",
    ]


def run_icefall_export():
    recipe = PATHS.icefall / ICEFALL.recipe
    env = dict(os.environ, PYTHONPATH=f"{PATHS.icefall}:{os.environ.get('PYTHONPATH', '')}")
    command = [sys.executable, "export-onnx-streaming.py", *model_flags(), *export_flags()]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=recipe, env=env, check=True)


def suffix():
    return (
        f"epoch-{EXPORT.epoch}-avg-{EXPORT.avg}"
        f"-chunk-{EXPORT.chunk_size}-left-{EXPORT.left_context_frames}"
    )


def collect():
    PATHS.onnx.mkdir(parents=True, exist_ok=True)
    files = {
        "encoder.int8.onnx": PATHS.exp / f"encoder-{suffix()}.int8.onnx",
        "decoder.onnx": PATHS.exp / f"decoder-{suffix()}.onnx",
        "joiner.int8.onnx": PATHS.exp / f"joiner-{suffix()}.int8.onnx",
        "tokens.txt": PATHS.lang / "tokens.txt",
        "bpe.model": PATHS.lang / "bpe.model",
    }
    for name, source in files.items():
        target = PATHS.onnx / name
        shutil.copy(source, target)
        print(f"{name}: {target.stat().st_size / 1e6:.2f} MB")


def main():
    run_icefall_export()
    collect()
    print("đã export vào", PATHS.onnx)


if __name__ == "__main__":
    main()
