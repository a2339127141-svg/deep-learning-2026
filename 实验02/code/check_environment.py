"""无需补全；运行 python check_environment.py 检查软件与形状运算。"""
import sys
import platform
import torch
import torchvision
import numpy
import sklearn
import matplotlib

print("Python:", platform.python_version())
print("Interpreter:", sys.executable)
for module in [torch, torchvision, numpy, sklearn, matplotlib]:
    print(module.__name__, module.__version__)
a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
assert (a @ a.T).shape == (3, 3)
print("CPU tensor check: OK")
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())
print("环境检查通过。现在补全当次实验代码，再运行 --smoke。")
