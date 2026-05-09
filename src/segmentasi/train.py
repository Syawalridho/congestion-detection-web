import torch, cv2, numpy as np
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os

IM_DIR, MSK_DIR = "images", "masks"
CLASSES = [0,1]            # binary: {0 bg, 1 objek}; multi-class contoh: [0,1,2,3]
N_CLASSES = len(CLASSES) if max(CLASSES)>1 else 1  # 1 utk binary (sigmoid), >1 utk multi (softmax)

tr_tf = A.Compose([
    A.Resize(512,512),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    ToTensorV2()
])
val_tf = A.Compose([A.Resize(512,512), ToTensorV2()])

class SegDS(Dataset):
    def __init__(self, names, tf):
        self.names, self.tf = names, tf
    def __len__(self): return len(self.names)
    def __getitem__(self, i):
        n = self.names[i]
        img = cv2.imread(os.path.join(IM_DIR, n+".jpg"))  # sesuaikan ekstensi
        if img is None:
            img = cv2.imread(os.path.join(IM_DIR, n+".png"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        msk = cv2.imread(os.path.join(MSK_DIR, n+".png"), cv2.IMREAD_UNCHANGED)
        aug = self.tf(image=img, mask=msk)
        x, y = aug["image"]/255.0, aug["mask"]
        if N_CLASSES==1:   # binary → y∈{0,1}, jadikan 1xHxW
            y = (y>0).astype(np.float32)[None,...]
        else:              # multi-class → one-hot KxHxW
            oh = np.zeros((max(CLASSES)+1,)+y.shape, dtype=np.float32)
            oh[y, np.arange(y.shape[0])[:,None], np.arange(y.shape[1])[None,:]] = 1.0
            y = oh[1:,:,:] if 0 in CLASSES else oh  # buang background channel jika mau
        return x.float(), torch.tensor(y).float()

names = [os.path.splitext(f)[0] for f in os.listdir(IM_DIR)]
split = int(0.8*len(names))
train_ds = SegDS(names[:split], tr_tf)
val_ds   = SegDS(names[split:], val_tf)
train_dl = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2)
val_dl   = DataLoader(val_ds, batch_size=4)

# Model U-Net + backbones (mis. ResNet34)
model = smp.Unet(encoder_name="resnet34", in_channels=3, classes=(1 if N_CLASSES==1 else (max(CLASSES))))
model = model.cuda()

# Loss: Binary → BCE+Dice; Multi-class → CE/Dice
dice = smp.losses.DiceLoss(mode="binary" if N_CLASSES==1 else "multiclass")
bce  = torch.nn.BCEWithLogitsLoss() if N_CLASSES==1 else torch.nn.CrossEntropyLoss()
opt  = torch.optim.AdamW(model.parameters(), lr=1e-3)

def step(dl, train=True):
    model.train(train)
    tot=0
    for x,y in dl:
        x = x.cuda()
        if N_CLASSES==1:
            y = y.cuda()
        else:
            # y one-hot → CE butuh label indeks
            y = torch.argmax(y.cuda(), dim=1)  # HxW kelas indeks
        with torch.set_grad_enabled(train):
            out = model(x)
            if N_CLASSES==1:
                loss = 0.5*bce(out, y) + 0.5*dice(out, y)
            else:
                loss = 0.5*bce(out, y) + 0.5*dice(out, torch.nn.functional.one_hot(y, num_classes=max(CLASSES)).permute(0,3,1,2).float())
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item()
    return tot/len(dl)

for epoch in range(30):
    tr = step(train_dl, True)
    va = step(val_dl, False)
    print(f"Epoch {epoch+1:02d} | train {tr:.4f} | val {va:.4f}")
