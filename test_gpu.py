import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())