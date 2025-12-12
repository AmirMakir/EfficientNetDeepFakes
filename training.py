import numpy as np
from tqdm import tqdm
from torch.cuda.amp import GradScaler
from sklearn.metrics import f1_score
from data import *
from model import *
import matplotlib.pyplot as plt


epochs = 50
total = sum(p.numel() for p in model.parameters())
scaler = GradScaler()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
train_labels = [train_dataset.labels[i] for i in train_set.indices]
class_counts = torch.tensor(np.bincount(train_labels), dtype=torch.float)
class_weights = class_counts.sum() / (class_counts * len(class_counts))
func_loss = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing = 0.01)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.02)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=1.5e-4,epochs=50,steps_per_epoch=len(datatrain),pct_start=0.1,anneal_strategy='cos', div_factor=10,final_div_factor=50)

best_acc = 0
patience = 7
patience_counter = 0
best_val_f1 = 0
train_losses, val_losses, val_f1_scores = [], [], []

for epoch in range(epochs):
    model.train()
    lm_count = 0
    loss_mean = 0
    train_loss = 0
    tqdm_data = tqdm(datatrain, leave=True)

    for images, labels in tqdm_data:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = func_loss(outputs, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        train_loss += loss.item()

        lm_count += 1
        loss_mean = 1/lm_count * loss.item() + (1 - 1/lm_count) * loss_mean
        tqdm_data.set_description(f"Epochs [{epoch + 1} / {epochs}], loss mean: {loss_mean:.4f}")

    train_loss /= len(datatrain)

    train_losses.append(train_loss)

    model.eval()
    val_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataval):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = func_loss(outputs, labels)
            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(dataval)
    val_f1 = f1_score(all_labels, all_preds, average='macro')

    val_losses.append(val_loss)
    val_f1_scores.append(val_f1)

    print(f"Epoch {epoch+1} | Val {val_loss:.4f} | F1 {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        torch.save(model.state_dict(), "best_model.pth")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping! Best F1: {best_val_f1:.4f}")
            break



plt.figure(figsize=(10,5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10,5))
plt.plot(val_f1_scores, label="Val F1 Score")
plt.xlabel("Epoch")
plt.ylabel("F1 Score")
plt.title("Validation F1 Score")
plt.legend()
plt.grid()
plt.show()