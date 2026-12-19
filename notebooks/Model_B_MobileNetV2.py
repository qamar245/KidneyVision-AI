#!/usr/bin/env python
# coding: utf-8

# # Model B - MobileNetV2
# 
# ## Kütüphaneler

# In[1]:


from pathlib import Path
import random
import time
from IPython.display import display

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

device


# ## Veri Yolları

# In[2]:


if Path("/content").exists():
    PROJECT_DIR = Path("/content/KidneyVision-AI")
    RAW_DIR = PROJECT_DIR / "data" / "raw"
else:
    PROJECT_DIR = Path("/mnt/c/Projects/KidneyVision-AI")
    RAW_DIR = Path("/mnt/c/Users/STC/Desktop/data/raw")

DATA_DIR = (
    RAW_DIR
    / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
    / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
)

splits = pd.read_csv(PROJECT_DIR / "data" / "splits.csv")

splits["split"].value_counts()


# ## Veri Hazırlama

# In[3]:


train_df = splits[splits["split"] == "train"].reset_index(drop=True)
val_df = splits[splits["split"] == "val"].reset_index(drop=True)
test_df = splits[splits["split"] == "test"].reset_index(drop=True)

train_df.head()


# ## Veri Dönüşümleri

# In[4]:


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ## Dataset

# In[5]:


class KidneyDataset(Dataset):
    def __init__(self, df, data_dir, transform=None):
        self.df = df
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(
            self.data_dir / row["relative_path"]
        ).convert("RGB")

        label = int(row["target"])

        if self.transform:
            image = self.transform(image)

        return image, label


# ## Veri Kümeleri

# In[6]:


train_dataset = KidneyDataset(
    train_df, DATA_DIR, train_transform
)

val_dataset = KidneyDataset(
    val_df, DATA_DIR, val_transform
)

test_dataset = KidneyDataset(
    test_df, DATA_DIR, val_transform
)

image, label = train_dataset[0]

image.shape, label


# ## DataLoader

# In[7]:


batch_size = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

len(train_loader), len(val_loader), len(test_loader)


# ## Sınıf Ağırlıkları

# In[8]:


class_counts = train_df["target"].value_counts().sort_index()

class_weights = len(train_df) / (4 * class_counts)

class_weights = torch.tensor(
    class_weights.values,
    dtype=torch.float32
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)

class_weights


# ## MobileNetV2 Modeli

# In[9]:


def create_model():
    model = models.mobilenet_v2(
        weights=MobileNet_V2_Weights.IMAGENET1K_V2
    )

    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[1] = nn.Linear(
        model.last_channel, 4
    )

    return model.to(device)


model = create_model()


# ## Model Parametreleri

# In[10]:


total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

frozen_params = total_params - trainable_params

total_params, trainable_params, frozen_params


# ## Eğitim Fonksiyonu

# In[11]:


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    for layer in model.features:
        if not any(p.requires_grad for p in layer.parameters()):
            layer.eval()

    total_loss = 0.0
    total_weight = 0.0

    predictions = []
    targets = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_weight = criterion.weight[labels].sum().item()

        total_loss += loss.item() * batch_weight
        total_weight += batch_weight

        predictions.extend(
            outputs.detach().argmax(dim=1).cpu().tolist()
        )

        targets.extend(labels.cpu().tolist())

    train_loss = total_loss / total_weight

    train_f1 = f1_score(
        targets, predictions, average="macro"
    )

    return train_loss, train_f1


# ## Değerlendirme Fonksiyonu

# In[12]:


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_weight = 0.0

    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_weight = criterion.weight[labels].sum().item()

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            predictions.extend(
                outputs.argmax(dim=1).cpu().tolist()
            )

            targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / total_weight

    accuracy = accuracy_score(targets, predictions)

    f1 = f1_score(
        targets, predictions, average="macro"
    )

    return avg_loss, accuracy, f1


# ## Eğitim Ayarları

# In[13]:


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seeds = [0, 1, 2]

head_epochs = 5
finetune_epochs = 25
patience = 5

head_lr = 0.001
finetune_lr = 0.0001


# ## Fine-Tuning

# In[14]:


def unfreeze_layers(model, scenario):
    for param in model.features.parameters():
        param.requires_grad = False

    if scenario == "B2":
        for param in model.features[-4:].parameters():
            param.requires_grad = True

    elif scenario == "B3":
        for param in model.features.parameters():
            param.requires_grad = True


# ## Model Eğitimi

# In[16]:


def train_scenario(model, seed, scenario, max_epochs, lr):
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    best_f1 = -1.0
    counter = 0
    history = []

    start_time = time.time()

    for epoch in range(max_epochs):
        train_loss, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_accuracy, val_f1 = evaluate(
            model, val_loader, criterion
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_f1": val_f1
        })

        print(
            f"{scenario} | Seed: {seed} | "
            f"Epoch: {epoch + 1}/{max_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_accuracy = val_accuracy
            best_epoch = epoch + 1
            counter = 0

            torch.save(
                model.state_dict(),
                PROJECT_DIR / "models"
                / f"mobilenet_{scenario}_seed{seed}.pth"
            )

        else:
            counter += 1

        pd.DataFrame(history).to_csv(
            PROJECT_DIR / "results"
            / f"mobilenet_{scenario}_seed{seed}_history.csv",
            index=False
        )

        if counter >= patience:
            print("Erken durdurma")
            break

    return {
        "scenario": scenario,
        "seed": seed,
        "lr": lr,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": total_params - trainable_params,
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "val_accuracy": best_accuracy,
        "val_f1": best_f1,
        "time_min": (time.time() - start_time) / 60
    }


# ## Eğitim Deneyleri

# In[37]:


train_models = False

models_dir = PROJECT_DIR / "models"
results_dir = PROJECT_DIR / "results"

result_path = results_dir / "mobilenet_final_results.csv"

required_files = [result_path]

for scenario in ["B1", "B2", "B3"]:
    for seed in seeds:
        required_files.append(
            models_dir / f"mobilenet_{scenario}_seed{seed}.pth"
        )
        required_files.append(
            results_dir / f"mobilenet_{scenario}_seed{seed}_history.csv"
        )

if not train_models:
    missing_files = [
        path.name for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        raise FileNotFoundError(f"Eksik dosyalar: {missing_files}")

    mobilenet_results_df = pd.read_csv(result_path)

else:
    if any(path.exists() for path in required_files):
        raise RuntimeError("Mevcut eğitim dosyaları korunuyor.")

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    mobilenet_results = []

    for seed in seeds:
        set_seed(seed)

        model = create_model()

        result = train_scenario(
            model, seed, "B1", head_epochs, head_lr
        )

        mobilenet_results.append(result)

        pd.DataFrame(mobilenet_results).to_csv(
            result_path, index=False
        )

        for scenario in ["B2", "B3"]:
            set_seed(seed)

            model = create_model()

            model.load_state_dict(
                torch.load(
                    models_dir / f"mobilenet_B1_seed{seed}.pth",
                    map_location=device,
                    weights_only=True
                )
            )

            unfreeze_layers(model, scenario)

            result = train_scenario(
                model, seed, scenario,
                finetune_epochs, finetune_lr
            )

            mobilenet_results.append(result)

            pd.DataFrame(mobilenet_results).to_csv(
                result_path, index=False
            )

    mobilenet_results_df = pd.DataFrame(mobilenet_results)

mobilenet_results_df


# ## MobileNetV2 Sonuçları

# In[38]:


mobilenet_results = mobilenet_results_df.copy()


# In[40]:


mobilenet_summary = mobilenet_results.groupby("scenario")[
    ["val_accuracy", "val_f1", "total_epochs", "time_min"]
].agg(["mean", "std"])

mobilenet_summary


# In[39]:


mobilenet_summary.to_csv(
    PROJECT_DIR / "results" / "mobilenet_final_summary.csv"
)


# ## Eğitim Grafikleri

# In[22]:


for scenario in ["B1", "B2", "B3"]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, seed in zip(axes, seeds):
        history = pd.read_csv(
            PROJECT_DIR / "results"
            / f"mobilenet_{scenario}_seed{seed}_history.csv"
        )

        ax.plot(
            history["epoch"],
            history["train_loss"],
            label="Train Loss"
        )

        ax.plot(
            history["epoch"],
            history["val_loss"],
            label="Validation Loss"
        )

        ax.set_title(f"{scenario} - Seed {seed}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PROJECT_DIR / "results"
        / f"mobilenet_{scenario}_loss_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# In[23]:


for scenario in ["B1", "B2", "B3"]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, seed in zip(axes, seeds):
        history = pd.read_csv(
            PROJECT_DIR / "results"
            / f"mobilenet_{scenario}_seed{seed}_history.csv"
        )

        ax.plot(
            history["epoch"],
            history["train_f1"],
            label="Train Macro-F1"
        )

        ax.plot(
            history["epoch"],
            history["val_f1"],
            label="Validation Macro-F1"
        )

        ax.set_title(f"{scenario} - Seed {seed}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PROJECT_DIR / "results"
        / f"mobilenet_{scenario}_f1_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ## Model Karşılaştırması

# In[24]:


cnn_results = pd.read_csv(
    PROJECT_DIR / "results" / "cnn_final_results.csv"
)

cnn_comparison = cnn_results.assign(scenario="CNN")

comparison = pd.concat(
    [cnn_comparison, mobilenet_results],
    ignore_index=True
)

comparison_summary = comparison.groupby("scenario")[
    ["val_accuracy", "val_f1"]
].agg(["mean", "std"])

comparison_summary


# In[25]:


model_order = ["CNN", "B1", "B2", "B3"]

means = comparison_summary.xs(
    "mean", axis=1, level=1
).loc[model_order]

stds = comparison_summary.xs(
    "std", axis=1, level=1
).loc[model_order]

ax = means.plot(
    kind="bar",
    yerr=stds,
    figsize=(9, 5),
    width=0.65,
    capsize=4
)

ax.set_title("Validation Performance Comparison")
ax.set_xlabel("Model")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_xticklabels(model_order, rotation=0)
ax.legend(["Accuracy", "Macro-F1"])
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "model_validation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

comparison_summary.to_csv(
    PROJECT_DIR / "results" / "model_validation_comparison.csv"
)


# ## Test Değerlendirmesi

# In[26]:


mobilenet_test_results = []

for scenario in ["B1", "B2", "B3"]:
    for seed in seeds:
        model = create_model()

        model.load_state_dict(
            torch.load(
                PROJECT_DIR / "models"
                / f"mobilenet_{scenario}_seed{seed}.pth",
                map_location=device,
                weights_only=True
            )
        )

        test_loss, test_accuracy, test_f1 = evaluate(
            model, test_loader, criterion
        )

        mobilenet_test_results.append({
            "scenario": scenario,
            "seed": seed,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_f1": test_f1
        })

mobilenet_test_results = pd.DataFrame(
    mobilenet_test_results
)

mobilenet_test_results.to_csv(
    PROJECT_DIR / "results"
    / "mobilenet_final_test_results.csv",
    index=False
)

mobilenet_test_results


# In[27]:


mobilenet_test_summary = mobilenet_test_results.groupby(
    "scenario"
)[["test_loss", "test_accuracy", "test_f1"]].agg(
    ["mean", "std"]
)

mobilenet_test_summary


# In[28]:


mobilenet_test_summary.to_csv(
    PROJECT_DIR / "results"
    / "mobilenet_final_test_summary.csv"
)


# ## Hata Analizi

# In[29]:


best_scenario = mobilenet_summary[
    ("val_f1", "mean")
].idxmax()

scenario_results = mobilenet_results[
    mobilenet_results["scenario"] == best_scenario
]

best_seed = int(
    scenario_results.loc[
        scenario_results["val_f1"].idxmax(), "seed"
    ]
)

print("En iyi senaryo:", best_scenario)
print("En iyi seed:", best_seed)


# ### Karışıklık Matrisi

# In[30]:


model = create_model()

model.load_state_dict(
    torch.load(
        PROJECT_DIR / "models"
        / f"mobilenet_{best_scenario}_seed{best_seed}.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

predictions = []
targets = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)

        predictions.extend(
            outputs.argmax(dim=1).cpu().tolist()
        )

        targets.extend(labels.tolist())

class_names = ["Cyst", "Normal", "Stone", "Tumor"]

cm = confusion_matrix(
    targets, predictions, labels=range(4)
)

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(4))
ax.set_yticks(range(4))

ax.set_xticklabels(class_names)
ax.set_yticklabels(class_names)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title(f"Confusion Matrix - {best_scenario}")

for i in range(4):
    for j in range(4):
        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2
            else "black"
        )

fig.colorbar(im, ax=ax)

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results"
    / "mobilenet_final_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ### Yanlış Sınıflandırılan Görüntüler

# In[32]:


wrong_indices = np.where(
    np.array(targets) != np.array(predictions)
)[0]

selected_indices = []
error_types = set()

for idx in wrong_indices:
    error_type = (targets[idx], predictions[idx])

    if error_type not in error_types:
        selected_indices.append(idx)
        error_types.add(error_type)

    if len(selected_indices) == 6:
        break

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax in axes.flat:
    ax.axis("off")

for ax, idx in zip(axes.flat, selected_indices):
    row = test_df.iloc[idx]

    image = Image.open(
        DATA_DIR / row["relative_path"]
    ).convert("RGB")

    ax.imshow(image)

    ax.set_title(
        f"Gerçek: {class_names[targets[idx]]}\n"
        f"Tahmin: {class_names[predictions[idx]]}"
    )

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results"
    / "mobilenet_final_misclassified.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ### Sınıf Bazlı Performans

# In[33]:


report = classification_report(
    targets,
    predictions,
    labels=range(4),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T

report_df.to_csv(
    PROJECT_DIR / "results"
    / "mobilenet_final_classification_report.csv"
)

report_df.round(4)


# ## Genel Model Karşılaştırması

# In[34]:


results_dir = PROJECT_DIR / "results"

baseline_results = pd.read_csv(
    results_dir / "baseline_results.csv"
)

cnn_val = pd.read_csv(
    results_dir / "cnn_final_results.csv"
)

cnn_test = pd.read_csv(
    results_dir / "cnn_final_test_results.csv"
)

mobilenet_val = pd.read_csv(
    results_dir / "mobilenet_final_results.csv"
)

mobilenet_test = pd.read_csv(
    results_dir / "mobilenet_final_test_results.csv"
)

cnn_combined = cnn_val.merge(
    cnn_test, on="seed", validate="one_to_one"
)

cnn_combined["model"] = "CNN"

mobilenet_combined = mobilenet_val.merge(
    mobilenet_test,
    on=["scenario", "seed"],
    validate="one_to_one"
)

mobilenet_combined["model"] = mobilenet_combined["scenario"]

all_results = pd.concat(
    [baseline_results, cnn_combined, mobilenet_combined],
    ignore_index=True
)

metrics = [
    "val_accuracy", "val_f1",
    "test_accuracy", "test_f1"
]

model_order = [
    "Majority", "Logistic Regression",
    "CNN", "B1", "B2", "B3"
]

final_comparison = (
    all_results.groupby("model")[metrics]
    .agg(["mean", "std"])
    .reindex(model_order)
)

final_comparison.round(4)


# In[35]:


comparison_path = results_dir / "final_model_comparison.csv"

final_comparison.to_csv(comparison_path)

means = final_comparison.xs(
    "mean", axis=1, level=1
)[["test_accuracy", "test_f1"]]

stds = final_comparison.xs(
    "std", axis=1, level=1
)[["test_accuracy", "test_f1"]]

ax = means.plot(
    kind="bar",
    yerr=stds,
    figsize=(12, 5),
    width=0.7,
    capsize=4
)

ax.set_title("Modellerin Test Performansları")
ax.set_xlabel("Model")
ax.set_ylabel("Skor")
ax.set_ylim(0, 1.05)
ax.set_xticklabels(means.index, rotation=0)
ax.legend(["Accuracy", "Macro-F1"])
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plot_path = results_dir / "final_test_comparison.png"

plt.savefig(plot_path, dpi=300, bbox_inches="tight")

plt.show()


# ## Model Karmaşıklığı ve Eğitim Süresi

# In[36]:


cnn_info = cnn_val.copy()

cnn_weights = torch.load(
    PROJECT_DIR / "models" / "cnn_final_seed0.pth",
    map_location="cpu",
    weights_only=True
)

cnn_info["model"] = "CNN"
cnn_info["total_params"] = sum(
    p.numel() for p in cnn_weights.values()
)
cnn_info["trainable_params"] = cnn_info["total_params"]
cnn_info["frozen_params"] = 0

mobilenet_info = mobilenet_val.copy()
mobilenet_info["model"] = mobilenet_info["scenario"]

head_info = mobilenet_info[
    mobilenet_info["scenario"] == "B1"
].set_index("seed")

for idx in mobilenet_info.index:
    if mobilenet_info.loc[idx, "scenario"] != "B1":
        seed = mobilenet_info.loc[idx, "seed"]

        mobilenet_info.loc[idx, "total_epochs"] += (
            head_info.loc[seed, "total_epochs"]
        )

        mobilenet_info.loc[idx, "time_min"] += (
            head_info.loc[seed, "time_min"]
        )

model_info = pd.concat(
    [cnn_info, mobilenet_info],
    ignore_index=True
)

complexity_summary = model_info.groupby("model").agg(
    total_params=("total_params", "first"),
    trainable_params=("trainable_params", "first"),
    frozen_params=("frozen_params", "first"),
    mean_epochs=("total_epochs", "mean"),
    mean_time_min=("time_min", "mean"),
    recorded_times=("time_min", "count")
)

complexity_summary = complexity_summary.reindex(
    ["CNN", "B1", "B2", "B3"]
)

complexity_path = results_dir / "model_complexity_summary.csv"

complexity_summary.to_csv(complexity_path)

complexity_summary.round(2)


# ## Ek Test Değerlendirmesi

# In[18]:


filtered_test_df = pd.read_csv(
    PROJECT_DIR / "data" / "filtered_test.csv"
)

filtered_dataset = KidneyDataset(
    filtered_test_df, DATA_DIR, val_transform
)

filtered_loader = DataLoader(
    filtered_dataset, batch_size=32, shuffle=False
)

filtered_results = []

for scenario in ["B1", "B2", "B3"]:
    for seed in [0, 1, 2]:
        model_filtered = create_model()

        model_filtered.load_state_dict(
            torch.load(
                PROJECT_DIR / "models"
                / f"mobilenet_{scenario}_seed{seed}.pth",
                map_location=device,
                weights_only=True
            )
        )

        model_filtered.eval()

        predictions = []
        targets = []

        with torch.no_grad():
            for images, labels in filtered_loader:
                outputs = model_filtered(images.to(device))
                predictions.extend(outputs.argmax(1).cpu().tolist())
                targets.extend(labels.tolist())

        filtered_results.append({
            "scenario": scenario,
            "seed": seed,
            "test_accuracy": accuracy_score(targets, predictions),
            "test_f1": f1_score(targets, predictions, average="macro")
        })

mobilenet_filtered_results = pd.DataFrame(filtered_results)

mobilenet_filtered_results.to_csv(
    PROJECT_DIR / "results" / "mobilenet_filtered_test_results.csv",
    index=False
)

display(mobilenet_filtered_results.groupby("scenario")[
    ["test_accuracy", "test_f1"]
].agg(["mean", "std"]))


# ## Nihai Model Karşılaştırma Tablosu

# In[16]:


performance = pd.read_csv(
    PROJECT_DIR / "results" / "final_model_comparison.csv",
    header=[0, 1],
    index_col=0
)

complexity = pd.read_csv(
    PROJECT_DIR / "results" / "model_complexity_summary.csv",
    index_col=0
)

final_table = complexity.reindex(performance.index).copy()

for metric in ["val_f1", "test_accuracy", "test_f1"]:
    final_table[f"{metric}_mean"] = performance[(metric, "mean")]
    final_table[f"{metric}_std"] = performance[(metric, "std")]

final_table.to_csv(
    PROJECT_DIR / "results" / "final_comparison_table.csv"
)

final_table.style.format(
    precision=4,
    na_rep="—"
).highlight_max(
    subset=["val_f1_mean", "test_accuracy_mean", "test_f1_mean"],
    color="lightgreen"
)


# In[17]:


cnn_filtered = pd.read_csv(
    PROJECT_DIR / "results" / "cnn_filtered_test_results.csv"
)

cnn_filtered["model"] = "CNN"

mobilenet_filtered = pd.read_csv(
    PROJECT_DIR / "results" / "mobilenet_filtered_test_results.csv"
).rename(columns={"scenario": "model"})

filtered_summary = pd.concat([
    cnn_filtered,
    mobilenet_filtered
]).groupby("model")[["test_accuracy", "test_f1"]].agg(["mean", "std"])

filtered_summary = filtered_summary.reindex(["CNN", "B1", "B2", "B3"])

filtered_summary.to_csv(
    PROJECT_DIR / "results" / "filtered_test_summary.csv"
)

filtered_summary.round(4)

