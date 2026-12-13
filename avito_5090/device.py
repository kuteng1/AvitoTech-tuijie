"""设备画像与后端开关（5090 版）。

只读设备能力，不假设型号：5090 与 5060 同为 sm_120，内核路径一致，差别只在规模。
显存预算一律用 `torch.cuda.mem_get_info` 的**实时空闲值**，不拿标称总显存做判断。
"""
from dataclasses import dataclass, asdict

import torch


@dataclass
class DeviceProfile:
    name: str
    major: int
    minor: int
    sms: int
    vram_gb: float
    total_bytes: int
    free_bytes: int
    bf16: bool
    torch: str
    cuda: str

    @property
    def is_blackwell(self):
        return (self.major, self.minor) >= (12, 0)

    @property
    def free_gb(self):
        return self.free_bytes / 2 ** 30

    def as_dict(self):
        return asdict(self)


def profile(index=0):
    """读取设备能力；没有 CUDA 直接报错，不静默退回 CPU。"""
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 设备：这是按 5090 设计的 GPU 执行路径")
    p = torch.cuda.get_device_properties(index)
    free, total = torch.cuda.mem_get_info(index)
    return DeviceProfile(name=p.name, major=p.major, minor=p.minor,
                         sms=p.multi_processor_count, vram_gb=total / 2 ** 30,
                         total_bytes=total, free_bytes=free,
                         bf16=torch.cuda.is_bf16_supported(),
                         torch=torch.__version__, cuda=torch.version.cuda or "?")


def apply_fast_backends(index=0, tf32=True, sdp=True):
    """打开 Blackwell 上有实际收益的后端，返回生效状态（便于写进 benchmark JSON）。"""
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 设备")
    torch.cuda.set_device(index)
    state = {"tf32": False, "sdp": False, "bf16": torch.cuda.is_bf16_supported()}
    if tf32:
        # matmul 管 GEMM，cudnn 管卷积；本模型无卷积，但损失里有少量 fp32 矩阵乘。
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        state["tf32"] = True
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    if sdp:
        # 检索层用 SDPA；这里只是不人为关闭任何实现，由 PyTorch 按 mask 形状挑。
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        state["sdp"] = True
    torch.backends.cudnn.benchmark = False
    return state


def memory_snapshot(index=0):
    """字节单位的显存快照，避免 GiB/MiB 混用。"""
    free, total = torch.cuda.mem_get_info(index)
    return {"total_bytes": total, "free_bytes": free,
            "allocated_bytes": torch.cuda.memory_allocated(index),
            "reserved_bytes": torch.cuda.memory_reserved(index),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(index)}


def has_triton():
    """torch.compile 在 CUDA 上需要 triton；没有就明确回落，而不是等第一次前向才炸。"""
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False
