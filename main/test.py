import torch
try:
    torch.cuda.init()
    print("cuda.init() OK")
    x = torch.tensor([1.0], device="cuda")
    print("tensor OK:", x)
except Exception as e:
    print("cuda.init() FAILED:", repr(e))