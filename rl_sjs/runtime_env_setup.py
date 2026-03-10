"""Runtime environment setup that must run before mujoco/brax imports."""
import os
import subprocess

# 렌더링 백엔드를 EGL로 설정
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

try:
    # NVIDIA GPU 존재 여부 확인
    HAS_NVIDIA_GPU = subprocess.run(
        ["nvidia-smi"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0
except FileNotFoundError:
    HAS_NVIDIA_GPU = False
    print("nvidia-smi not found; assuming no NVIDIA GPU is present.")
    exit(0)

# GPU가 없으면 JAX 실행 환경을 CPU로 강제 설정
# if not HAS_NVIDIA_GPU:
#     os.environ.setdefault("JAX_PLATFORMS", "cpu")
