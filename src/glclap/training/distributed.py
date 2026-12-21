"""DDP utilities for multi-GPU contrastive training."""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel as DDP
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DDP = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int


def setup_distributed() -> DistributedContext | None:
    """Init NCCL process group from torchrun env vars. Returns None if not distributed."""

    rank_str = os.environ.get("RANK")
    local_rank_str = os.environ.get("LOCAL_RANK")
    world_size_str = os.environ.get("WORLD_SIZE")

    if rank_str is None or local_rank_str is None or world_size_str is None:
        return None

    rank = int(rank_str)
    local_rank = int(local_rank_str)
    world_size = int(world_size_str)

    if world_size <= 1:
        return None

    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)

    return DistributedContext(rank=rank, local_rank=local_rank, world_size=world_size)


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


class _GatherWithGrad(torch.autograd.Function):
    """all_gather that preserves gradients on the local rank's slice."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        world_size = dist.get_world_size()
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor)
        # Verify uniform batch size - backward slicing assumes it
        sizes = [g.shape[0] for g in gathered]
        if len(set(sizes)) != 1:
            raise RuntimeError(
                f"_GatherWithGrad requires uniform batch sizes across ranks, got {sizes}"
            )
        ctx.rank = dist.get_rank()
        ctx.batch_size = tensor.shape[0]
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        start = ctx.rank * ctx.batch_size
        end = start + ctx.batch_size
        return grad_output[start:end]


def gather_embeddings_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """all_gather [B,D] -> [B_total,D] with gradient flow on local rank's slice."""

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    return _GatherWithGrad.apply(tensor)


def gather_frame_embeddings_with_grad(
    frames: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """all_gather [B,T,D] frames and [B,T] mask, padding T to global max first."""

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return frames, mask

    world_size = dist.get_world_size()
    local_T = torch.tensor([frames.shape[1]], device=frames.device, dtype=torch.long)
    all_T = [torch.zeros_like(local_T) for _ in range(world_size)]
    dist.all_gather(all_T, local_T)
    global_max_T = max(t.item() for t in all_T)

    B, T, D = frames.shape
    if T < global_max_T:
        pad_frames = torch.zeros(B, global_max_T - T, D, device=frames.device, dtype=frames.dtype)
        frames = torch.cat([frames, pad_frames], dim=1)
        if mask is not None:
            pad_mask = torch.zeros(B, global_max_T - T, device=mask.device, dtype=mask.dtype)
            mask = torch.cat([mask, pad_mask], dim=1)

    gathered_frames = _GatherWithGrad.apply(frames)
    if mask is not None:
        gathered_mask_list = [torch.zeros_like(mask) for _ in range(world_size)]
        dist.all_gather(gathered_mask_list, mask)
        gathered_mask = torch.cat(gathered_mask_list, dim=0)
    else:
        gathered_mask = None

    return gathered_frames, gathered_mask


def reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """all_reduce mean across ranks."""

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt
