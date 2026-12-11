import copy
import re
from types import SimpleNamespace

import k2
import sentencepiece as spm
import torch
from lhotse import load_manifest_lazy
from lhotse.dataset import DynamicBucketingSampler, K2SpeechRecognitionDataset, SpecAugment
from lhotse.utils import fix_random_seed
from torch.utils.data import DataLoader

from config import DATA, PATHS, TRAIN
from network import build, load_pretrained

from icefall.checkpoint import load_checkpoint, save_checkpoint, update_averaged_model
from icefall.utils import get_parameter_groups_with_lrs
from optim import Eden, ScaledAdam

SUBSAMPLING = 4


def tokenizer():
    sp = spm.SentencePieceProcessor()
    sp.load(str(PATHS.lang / "bpe.model"))
    return sp


def keep(cut, sp):
    if cut.duration < DATA.min_duration or cut.duration > DATA.max_duration:
        return False
    frames = ((cut.num_frames - 7) // 2 + 1) // 2
    return frames >= len(sp.encode(cut.supervisions[0].text, out_type=str))


def augmentation():
    return SpecAugment(
        time_warp_factor=TRAIN.time_warp_factor,
        num_frame_masks=TRAIN.num_frame_masks,
        features_mask_size=TRAIN.features_mask_size,
        num_feature_masks=TRAIN.num_feature_masks,
        frames_mask_size=TRAIN.frames_mask_size,
    )


def train_loader(sp):
    cuts = load_manifest_lazy(PATHS.data / "train_cuts.jsonl.gz").filter(lambda cut: keep(cut, sp))
    sampler = DynamicBucketingSampler(
        cuts,
        max_duration=TRAIN.max_duration,
        shuffle=True,
        num_buckets=TRAIN.num_buckets,
        buffer_size=TRAIN.num_buckets * 5000,
        drop_last=True,
    )
    dataset = K2SpeechRecognitionDataset(input_transforms=[augmentation()], return_cuts=True)
    return DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=TRAIN.num_workers)


def dev_loader():
    cuts = load_manifest_lazy(PATHS.data / "dev_cuts.jsonl.gz")
    sampler = DynamicBucketingSampler(cuts, max_duration=TRAIN.max_duration, shuffle=False)
    dataset = K2SpeechRecognitionDataset(return_cuts=True)
    return DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=TRAIN.num_workers)


def set_batch_count(model, step):
    count = step * TRAIN.max_duration / TRAIN.ref_duration
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = count
        if hasattr(module, "name"):
            module.name = name


def loss_scales(step):
    warm = min(step / TRAIN.warm_step, 1.0)
    simple = 1.0 - warm * (1.0 - TRAIN.simple_loss_scale)
    pruned = 0.1 + 0.9 * warm
    return simple, pruned


def compute_loss(model, batch, sp, step, device):
    features = batch["inputs"].to(device)
    lengths = batch["supervisions"]["num_frames"].to(device)
    labels = k2.RaggedTensor(sp.encode(batch["supervisions"]["text"], out_type=int))
    simple_loss, pruned_loss, _, _, _ = model(
        x=features,
        x_lens=lengths,
        y=labels,
        prune_range=TRAIN.prune_range,
        am_scale=TRAIN.am_scale,
        lm_scale=TRAIN.lm_scale,
    )
    simple_scale, pruned_scale = loss_scales(step)
    frames = (lengths // SUBSAMPLING).sum().item()
    return simple_scale * simple_loss + pruned_scale * pruned_loss, frames


def autocast():
    return torch.amp.autocast("cuda", enabled=TRAIN.use_fp16, dtype=torch.float16)


def nudge_grad_scale(scaler, batch_index):
    scale = scaler._scale.item()
    if (
        batch_index % 25 == 0
        and scale < 2.0
        or batch_index % 100 == 0
        and scale < 8.0
        or batch_index % 400 == 0
        and scale < 32.0
    ):
        scaler.update(scale * 2.0)


def latest_epoch():
    names = [re.fullmatch(r"epoch-(\d+)\.pt", path.name) for path in PATHS.exp.glob("epoch-*.pt")]
    epochs = [int(name[1]) for name in names if name]
    return max(epochs, default=0)


def dev_loss(model, loader, sp, step, device):
    model.eval()
    total = frames = 0.0
    with torch.no_grad(), autocast():
        for batch in loader:
            loss, count = compute_loss(model, batch, sp, step, device)
            total += loss.item()
            frames += count
    model.train()
    return total / frames


def train_epoch(state, epoch, sp, loaders, device):
    model, optimizer, scheduler, scaler = state.model, state.optimizer, state.scheduler, state.scaler
    train_dl, dev_dl = loaders
    model.train()
    for batch_index, batch in enumerate(train_dl):
        if batch_index % 10 == 0:
            set_batch_count(model, state.step)
        state.step += 1
        with autocast():
            loss, frames = compute_loss(model, batch, sp, state.step, device)
        scaler.scale(loss).backward()
        scheduler.step_batch(state.step)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        if state.step % TRAIN.average_period == 0:
            update_averaged_model(
                params=SimpleNamespace(batch_idx_train=state.step, average_period=TRAIN.average_period),
                model_cur=model,
                model_avg=state.model_avg,
            )
        if TRAIN.use_fp16:
            nudge_grad_scale(scaler, batch_index)
        if batch_index % TRAIN.log_interval == 0:
            print(
                f"epoch {epoch} batch {batch_index} bước {state.step}: loss {loss.item() / frames:.4f}"
                f" lr {max(scheduler.get_last_lr()):.2e} grad_scale {scaler._scale.item():.1f}",
                flush=True,
            )
    print(f"epoch {epoch} xong, dev loss {dev_loss(model, dev_dl, sp, state.step, device):.4f}", flush=True)


def save(state, epoch, sampler):
    save_checkpoint(
        filename=PATHS.exp / f"epoch-{epoch}.pt",
        model=state.model,
        model_avg=state.model_avg,
        params={"average_period": TRAIN.average_period, "batch_idx_train": state.step, "cur_epoch": epoch},
        optimizer=state.optimizer,
        scheduler=state.scheduler,
        scaler=state.scaler,
        sampler=sampler,
    )


def prepare(sp, device):
    model = build(vocab_size=sp.get_piece_size(), blank_id=sp.piece_to_id("<blk>"))
    start = latest_epoch()
    if start == 0:
        load_pretrained(model)
    model_avg = copy.deepcopy(model).to(torch.float64)
    model.to(device)
    optimizer = ScaledAdam(
        get_parameter_groups_with_lrs(model, lr=TRAIN.base_lr, include_names=True),
        lr=TRAIN.base_lr,
        clipping_scale=TRAIN.clipping_scale,
    )
    scheduler = Eden(optimizer, TRAIN.lr_batches, TRAIN.lr_epochs, warmup_start=TRAIN.warmup_start)
    scaler = torch.amp.GradScaler("cuda", enabled=TRAIN.use_fp16, init_scale=1.0)
    state = SimpleNamespace(
        model=model, model_avg=model_avg, optimizer=optimizer, scheduler=scheduler, scaler=scaler, step=0
    )
    if start > 0:
        checkpoint = load_checkpoint(
            PATHS.exp / f"epoch-{start}.pt",
            model=model,
            model_avg=model_avg,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            strict=True,
        )
        state.step = checkpoint["batch_idx_train"]
        print(f"tiếp tục từ epoch {start}, bước {state.step}", flush=True)
    return state, start


def main():
    fix_random_seed(TRAIN.seed)
    PATHS.exp.mkdir(parents=True, exist_ok=True)
    device = torch.device(TRAIN.device)
    sp = tokenizer()
    state, start = prepare(sp, device)
    print(f"model có {sum(p.numel() for p in state.model.parameters())} tham số", flush=True)
    train_dl, dev_dl = train_loader(sp), dev_loader()
    for epoch in range(start + 1, TRAIN.epochs + 1):
        state.scheduler.step_epoch(epoch - 1)
        fix_random_seed(TRAIN.seed + epoch - 1)
        train_dl.sampler.set_epoch(epoch - 1)
        train_epoch(state, epoch, sp, (train_dl, dev_dl), device)
        save(state, epoch, train_dl.sampler)
    print("train xong", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
