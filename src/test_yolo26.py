from ultralytics import YOLO
import torch 
print("cuda : ", torch.cuda.get_device_name(0))

if torch.cuda.is_available():
    print("GPU" , torhc.cuda.get_device_name(0))
model = YOLO("yolo26n.pt")
print("YOLO26 nano model loaded")

