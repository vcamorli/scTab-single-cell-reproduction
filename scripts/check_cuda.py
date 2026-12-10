import os
import glob
import ctypes
import torch

print("=== CUDA DIAGNOSTICS ===", flush=True)

for key in [
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "PATH"
]:
    print(key, "=", os.environ.get(key), flush=True)

print("NVIDIA devices:", glob.glob("/dev/nvidia*"))

print(
    "Injected driver libraries:",
    glob.glob("/.singularity.d/libs/libcuda*")
)

try:
    driver = ctypes.CDLL("libcuda.so.1")
    status = driver.cuInit(0)
    print("CUDA driver initialization code:", status)

    if status != 0:
        name = ctypes.c_char_p()
        driver.cuGetErrorName(status, ctypes.byref(name))
        print("CUDA driver error:", name.value)

except Exception as e:
    print("Driver loading error:", repr(e))

print("PyTorch:", torch.__version__)
print("PyTorch CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

# Force initialization to obtain a detailed error
torch.cuda.init()

print("GPU name:", torch.cuda.get_device_name(0))

x = torch.rand(1000, 1000, device="cuda")

print("GPU tensor test:", x.mean().item())
print("CUDA TEST PASSED", flush=True)
