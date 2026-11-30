# %%
import torch
from pathlib import Path
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd,
    RandRotated, RandFlipd, RandZoomd,RandGaussianNoised, 
    EnsureTyped, Activations, AsDiscrete,Resized
)
from monai.data import Dataset, DataLoader, decollate_batch
from monai.networks.nets import DynUNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from torch.utils.tensorboard import SummaryWriter
from monai.utils import set_determinism

# %%
set_determinism(seed=42)

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
ROI_SIZE = (512, 512) 
BATCH_SIZE = 10
EPOCHS = 1000
NUM_CLASSES = 2  

# %%

log_dir=Path("runs/monai_seg_logs")

data_root = Path("/home/neo/data/merge/")
image_files = sorted((data_root / 'new_image').glob("*.png"))
mask_files = sorted((data_root / 'new_mask').glob("*.png"))

data_dicts = [{"image": image, "label": mask} for image, mask in zip(image_files, mask_files)]

train_size = int(0.9 * len(data_dicts))
train_files, validate_files = data_dicts[:train_size], data_dicts[train_size:]

# %%
train_transforms = Compose([
    LoadImaged(keys=["image", "label"], reader="PILReader",reverse_indexing=False), 
    EnsureChannelFirstd(keys=["image", "label"]),
    ScaleIntensityd(keys=["image"]), 
    
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=[0,1]),
    RandZoomd(keys=["image", "label"], min_zoom=0.8, max_zoom=1.2, prob=0.5),
    RandRotated(keys=["image", "label"], range_x=15, prob=0.5, keep_size=True),
    RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.1),
    EnsureTyped(keys=["image", "label"]),
])

validate_transforms = Compose([
    LoadImaged(keys=["image", "label"], reader="PILReader",reverse_indexing=False),
    EnsureChannelFirstd(keys=["image", "label"]),
    ScaleIntensityd(keys=["image"]),
    EnsureTyped(keys=["image", "label"]),
])

train_dataset = Dataset(data=train_files, transform=train_transforms)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=16,pin_memory=True)

validate_dataset = Dataset(data=validate_files, transform=validate_transforms)
validate_loader = DataLoader(validate_dataset, batch_size=1, num_workers=4,pin_memory=True) 

# %%
model = DynUNet(
    spatial_dims=2,
    in_channels=3,  
    out_channels=NUM_CLASSES,
    kernel_size=[3, 3, 3, 3, 3], 
    strides=[1, 2, 2, 2, 2],
    upsample_kernel_size=[2, 2, 2, 2],
    norm_name="batch",
    deep_supervision=True,
    res_block=True
).to(device)

loss_function = DiceCELoss(to_onehot_y=True, softmax=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler()
dice_metric = DiceMetric(include_background=False, reduction="mean")

# %%
best_metric = -1
best_metric_epoch = -1

post_pred = Compose([Activations(softmax=True), AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)])
post_label = Compose([AsDiscrete(to_onehot=NUM_CLASSES)])

writer = SummaryWriter(log_dir)

def train(epoch):
    model.train()
    epoch_loss = 0
    for batch_data in train_loader:
        inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast(device_type="cuda"):
            outputs = model(inputs)
            preds_unbind = torch.unbind(outputs, dim=1)
    
            weights = [0.5 ** i for i in range(len(preds_unbind))]
            weights = [w / sum(weights) for w in weights]  # 归一化，让权重和为 1
            
            total_loss = 0.0
            for pred, weight in zip(preds_unbind, weights):
                total_loss += weight * loss_function(pred, labels)
            
            # loss = loss_function(outputs, labels)
            
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
           
        epoch_loss += total_loss.item()
        
    lr_scheduler.step()
    epoch_loss /= len(train_loader)
    print(f"Epoch {epoch + 1}/{EPOCHS}, Train Loss: {epoch_loss:.4f}")
    
    writer.add_scalar("Train/Loss", epoch_loss, epoch)

def validate(epoch):
    model.eval()
    with torch.no_grad():
        for val_step, val_data in enumerate(validate_loader):
            val_inputs, val_labels = val_data["image"].to(device), val_data["label"].to(device)
            
            with torch.amp.autocast(device_type="cuda"):
                val_outputs = model(val_inputs)
            
            MAX_VISUAL_IMAGES = 2  
            
            if val_step < MAX_VISUAL_IMAGES:
                img_tensor = val_inputs[0].cpu()
                label_tensor = val_labels[0].cpu().float() / (NUM_CLASSES - 1)
                pred_tensor = torch.argmax(val_outputs[0], dim=0, keepdim=True).cpu().float() / (NUM_CLASSES - 1)

                writer.add_image(f"Val_Samples/Sample_{val_step}/1_Input", img_tensor, epoch)
                writer.add_image(f"Val_Samples/Sample_{val_step}/2_Ground_Truth", label_tensor, epoch)
                writer.add_image(f"Val_Samples/Sample_{val_step}/3_Prediction", pred_tensor, epoch)

            val_outputs_list = [post_pred(i) for i in decollate_batch(val_outputs)]
            val_labels_list = [post_label(i) for i in decollate_batch(val_labels)]
            
            dice_metric(y_pred=val_outputs_list, y=val_labels_list)

        metric = dice_metric.aggregate().item()
        dice_metric.reset()
        
        writer.add_scalar("Val/Dice_Metric", metric, epoch)
        return metric

# %%
for epoch in range(EPOCHS):
    train(epoch)
    metric = validate(epoch)
    if metric > best_metric:
            best_metric = metric
            best_metric_epoch = epoch + 1
            torch.save(model.state_dict(), "best_metric_model.pth")
            print(f"--> Saved New Best Model with Dice: {best_metric:.4f}")    
            
print(f"训练完成！最高 Dice 精度: {best_metric:.4f} 出现在第 {best_metric_epoch} 代。")
writer.close()


