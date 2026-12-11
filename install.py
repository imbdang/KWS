import re
import subprocess
import sys
import tarfile
import urllib.request

from config import ICEFALL, PATHS, PRETRAINED

K2_PAGE = "https://k2-fsa.github.io/k2/cuda.html"
FALLBACK_TORCH = "2.9.1"
FALLBACK_CUDA = "12.6"
FALLBACK_INDEX = "https://download.pytorch.org/whl/cu126"
PACKAGES = (
    "lhotse lilcom kaldifst kaldialign pypinyin sentencepiece onnx onnxruntime sherpa-onnx soundfile huggingface_hub"
)


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def python_output(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout


def torch_info():
    probe = (
        "import torch, sys; print(torch.__version__.split('+')[0], torch.version.cuda,"
        " f'cp{sys.version_info.major}{sys.version_info.minor}')"
    )
    return python_output(probe).split()


def k2_wheel(wheels, torch_version, cuda_version, python_tag):
    tag = f"+cuda{cuda_version}.torch{torch_version}-{python_tag}-"
    found = sorted(wheel for wheel in wheels if tag in wheel and "x86_64" in wheel)
    return found[-1] if found else None


def install_packages():
    torch_version, cuda_version, python_tag = torch_info()
    print("torch", torch_version, "cuda", cuda_version, python_tag, flush=True)
    page = urllib.request.urlopen(K2_PAGE).read().decode()
    wheels = re.findall(r'href="([^"]+/k2-[^"/]+\.whl)"', page)
    wheel = k2_wheel(wheels, torch_version, cuda_version, python_tag)
    if wheel is None:
        sh(f"pip install -q torch=={FALLBACK_TORCH} torchaudio=={FALLBACK_TORCH} --index-url {FALLBACK_INDEX}")
        wheel = k2_wheel(wheels, FALLBACK_TORCH, FALLBACK_CUDA, python_tag)
    print("k2:", wheel, flush=True)
    sh(f"pip install -q '{wheel}'")
    sh(f"pip install -q {PACKAGES}")


def clone_icefall():
    if not PATHS.icefall.exists():
        sh(f"git clone {ICEFALL.repo} {PATHS.icefall}")
    sh(f"cd {PATHS.icefall} && git checkout -q {ICEFALL.commit}")


def download_pretrained():
    if (PATHS.pretrained / PRETRAINED.checkpoint).exists():
        print("model gốc đã có, bỏ qua", flush=True)
        return
    archive = PATHS.pretrained / PRETRAINED.url.rsplit("/", 1)[1]
    print("tải", PRETRAINED.url, flush=True)
    urllib.request.urlretrieve(PRETRAINED.url, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(PATHS.pretrained, filter="data")
    archive.unlink()


def make_folders():
    for folder in (PATHS.vivos, PATHS.data, PATHS.lang, PATHS.pretrained, PATHS.exp, PATHS.onnx):
        folder.mkdir(parents=True, exist_ok=True)


def show_versions():
    probe = (
        "import torch, k2.version, lhotse; print('torch', torch.__version__, '| k2', k2.version.__version__,"
        " '| lhotse', lhotse.__version__, '|', torch.cuda.device_count(), 'GPU')"
    )
    print(python_output(probe), end="", flush=True)


def main():
    make_folders()
    install_packages()
    clone_icefall()
    download_pretrained()
    show_versions()


if __name__ == "__main__":
    main()
