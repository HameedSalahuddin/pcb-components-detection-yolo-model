
import torch
import ultralytics
from ultralytics import YOLO

print("Ultralytics:", ultralytics.__version__)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

model = YOLO("yolo26n.pt")

print("YOLO26 Nano loaded successfully!")
print("Model task:", model.task)
