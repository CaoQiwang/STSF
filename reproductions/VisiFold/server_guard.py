"""Guard the STSF experiment entry points against a local macOS launch."""
import os
import sys

def server_only():
    if sys.platform == 'darwin':
        raise SystemExit('仅允许在科研服务器上运行本实验。本机不启动训练、推理、复现或评测。')

def training_device(device):
    server_only()
    if device != 'cuda':
        raise SystemExit('本实验使用已协调的服务器 CUDA 卡，不自动回退到其他设备。')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if visible in ('', '-1') or ',' in visible:
        raise SystemExit('请用 CUDA_VISIBLE_DEVICES 明确指定一张已协调的服务器 GPU。')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('服务器 CUDA 不可用，已停止。')
