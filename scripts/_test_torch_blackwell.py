import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("capability sm:", torch.cuda.get_device_capability(0))
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = x @ x.T
torch.cuda.synchronize()
print("matmul OK:", y.shape, y.dtype)
print("BLACKWELL_OK")
