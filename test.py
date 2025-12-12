from model import *
from data import *
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, classification_report

model.load_state_dict(torch.load("best_model.pth"))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in dataval:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

precision = precision_score(all_labels, all_preds, average='macro')
recall = recall_score(all_labels, all_preds, average='macro')
f1_macro = f1_score(all_labels, all_preds, average='macro')

f1_per_class = f1_score(all_labels, all_preds, average=None)

print(f"Precision (macro): {precision:.4f}")
print(f"Recall    (macro): {recall:.4f}")
print(f"F1-score  (macro): {f1_macro:.4f}")

for i, f1_c in enumerate(f1_per_class):
    print(f"F1-score class {i}: {f1_c:.4f}")