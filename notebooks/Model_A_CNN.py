#!/usr/bin/env python
# coding: utf-8

# # KidneyVision AI
# 
# ## Model A - CNN

# ## 1. Ortam Bilgileri

# In[2]:


import sys
import random
import hashlib
from pathlib import Path
from IPython.display import display

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

from scipy.fft import dctn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ## 2. Veri Setinin Yüklenmesi

# In[35]:


if Path("/content").exists():
    PROJECT_DIR = Path("/content/KidneyVision-AI")
    RAW_DIR = PROJECT_DIR / "data" / "raw"
else:
    PROJECT_DIR = Path("/mnt/c/Projects/KidneyVision-AI")
    RAW_DIR = Path("/mnt/c/Users/STC/Desktop/data/raw")

DATASET_DIR = (
    RAW_DIR
    / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
    / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
)

CSV_PATH = RAW_DIR / "kidneyData.csv"

print("Proje klasörü:", PROJECT_DIR.exists())
print("Veri seti klasörü:", DATASET_DIR.exists())
print("CSV dosyası:", CSV_PATH.is_file())
(PROJECT_DIR / "data").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "models").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "results").mkdir(parents=True, exist_ok=True)


# In[4]:


df = pd.read_csv(CSV_PATH)

print("Satır sayısı:", df.shape[0])
print("Sütun sayısı:", df.shape[1])
print("Sütun isimleri:", df.columns.tolist())

display(df.head())


# ## 3. Veri Analizi

# In[5]:


print("Eksik değerler:")
print(df.isnull().sum())

print("\nTekrarlanan satırlar:", df.duplicated().sum())
print("Tekrarlanan görüntü ID:", df["image_id"].duplicated().sum())


# In[6]:


class_counts = df["Class"].value_counts()
class_percentages = df["Class"].value_counts(normalize=True) * 100

class_distribution = pd.DataFrame({
    "Görüntü sayısı": class_counts,
    "Yüzde (%)": class_percentages.round(2)
})

display(class_distribution)


# In[7]:


plt.figure(figsize=(8, 5))

plt.bar(
    class_counts.index,
    class_counts.values,
    color=["steelblue", "orange", "indianred", "seagreen"]
)

plt.title("Veri Setindeki Sınıf Dağılımı")
plt.xlabel("Sınıflar")
plt.ylabel("Görüntü Sayısı")

for i, count in enumerate(class_counts.values):
    plt.text(i, count + 50, str(count), ha="center")

plt.ylim(0, 5600)
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "class_distribution.png",
    dpi=300
)

plt.show()


# In[8]:


display(
    df.groupby(["Class", "diag", "target"])
    .size()
    .reset_index(name="Görüntü sayısı")
)


# ## 4. Veri Temizleme

# In[9]:


df["local_path"] = df.apply(
    lambda row: str(
        DATASET_DIR / row["Class"] / (row["image_id"] + ".jpg")
    ),
    axis=1
)

missing_files = [
    path for path in df["local_path"]
    if not Path(path).is_file()
]

actual_files = {
    str(path) for path in DATASET_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() == ".jpg"
}

expected_files = set(df["local_path"])

extra_files = actual_files - expected_files

print("Eksik görüntüler:", len(missing_files))
print("Fazladan görüntüler:", len(extra_files))
print("Eşleşen görüntüler:", len(actual_files & expected_files))


# In[10]:


corrupted_images = []

for path in tqdm(df["local_path"]):
    try:
        with Image.open(path) as img:
            img.load()
    except Exception:
        corrupted_images.append(path)

print("Bozuk görüntü sayısı:", len(corrupted_images))


# In[11]:


image_hashes = []

for path in tqdm(df["local_path"]):
    with open(path, "rb") as file:
        image_hashes.append(
            hashlib.sha256(file.read()).hexdigest()
        )

df["image_hash"] = image_hashes

duplicate_count = df["image_hash"].duplicated().sum()

print("Tekrarlanan görüntü sayısı:", duplicate_count)


# In[12]:


duplicates = df[df["image_hash"].duplicated(keep=False)]

display(
    duplicates.groupby("Class")
    .size()
    .reset_index(name="Görüntü sayısı")
)

label_conflicts = df.groupby("image_hash")["Class"].nunique()

print("Tekrarlanan görüntü grubu:", duplicates["image_hash"].nunique())
print("Farklı etiketli görüntü grubu:", (label_conflicts > 1).sum())


# In[13]:


df_clean = df.drop_duplicates(
    subset="image_hash",
    keep="first"
).reset_index(drop=True)

print("Orijinal görüntü sayısı:", len(df))
print("Çıkarılan görüntü sayısı:", len(df) - len(df_clean))
print("Temiz görüntü sayısı:", len(df_clean))

display(df_clean["Class"].value_counts())


# In[14]:


before_counts = df["Class"].value_counts()
after_counts = df_clean["Class"].value_counts()

comparison = pd.DataFrame({
    "Temizlik öncesi": before_counts,
    "Temizlik sonrası": after_counts
})

display(comparison)

comparison.plot(
    kind="bar",
    figsize=(9, 5),
    color=["steelblue", "seagreen"],
    rot=0
)

plt.title("Temizlik Öncesi ve Sonrası Sınıf Dağılımı")
plt.xlabel("Sınıflar")
plt.ylabel("Görüntü Sayısı")
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "cleaning_comparison.png",
    dpi=300
)

plt.show()


# ## 5. Görüntü Analizi

# In[15]:


metadata_keys = set()
exif_count = 0

for path in tqdm(df_clean["local_path"]):
    with Image.open(path) as img:
        metadata_keys.update(img.info.keys())

        if len(img.getexif()) > 0:
            exif_count += 1

print("Metadata alanları:", sorted(metadata_keys))
print("EXIF içeren görüntü sayısı:", exif_count)


# In[16]:


pixel_hashes = []

for path in tqdm(df_clean["local_path"]):
    with Image.open(path) as img:
        img = img.convert("RGB")

        pixel_data = str(img.size).encode() + img.tobytes()
        pixel_hash = hashlib.sha256(pixel_data).hexdigest()

        pixel_hashes.append(pixel_hash)

df_clean["pixel_hash"] = pixel_hashes

print("Aynı piksel içeriğine sahip tekrar sayısı:",
      df_clean["pixel_hash"].duplicated().sum())


# In[17]:


image_sizes = []

for path in tqdm(df_clean["local_path"]):
    with Image.open(path) as img:
        image_sizes.append(img.size)

df_clean["width"] = [size[0] for size in image_sizes]
df_clean["height"] = [size[1] for size in image_sizes]

display(
    df_clean.groupby(["width", "height"])
    .size()
    .reset_index(name="Görüntü sayısı")
    .sort_values("Görüntü sayısı", ascending=False)
    .head(15)
)


# In[18]:


fig, axes = plt.subplots(4, 3, figsize=(12, 12))

classes = ["Cyst", "Normal", "Stone", "Tumor"]

for i, class_name in enumerate(classes):
    samples = df_clean[df_clean["Class"] == class_name].sample(
        n=3, random_state=42
    )

    for j, path in enumerate(samples["local_path"]):
        with Image.open(path) as img:
            axes[i, j].imshow(img.convert("RGB"))

        axes[i, j].set_title(class_name)
        axes[i, j].axis("off")

plt.suptitle("Veri Setinden Örnek Görüntüler", fontsize=16)
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "sample_images.png",
    dpi=300
)

plt.show()


# ## 6. CNN Mimarisi

# In[19]:


class KidneyCNN(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 4)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.features(x)
        x = self.dropout(x)
        x = self.classifier(x)
        return x


model = KidneyCNN()

print(model)


# In[20]:


total_params = sum(p.numel() for p in model.parameters())

trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print("Toplam parametre sayısı:", total_params)
print("Eğitilebilir parametre sayısı:", trainable_params)


# In[21]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = model.to(device)
model.eval()

x = torch.randn(4, 3, 224, 224).to(device)

with torch.no_grad():
    output = model(x)

print("Cihaz:", device)
print("Giriş boyutu:", x.shape)
print("Çıkış boyutu:", output.shape)


# ## 7. Benzer Görüntülerin Gruplanması

# In[22]:


def perceptual_hash(path):
    with Image.open(path) as img:
        img = img.convert("L").resize((32, 32))
        pixels = np.asarray(img, dtype=np.float32)

    coefficients = dctn(pixels, norm="ortho")[:8, :8]
    median = np.median(coefficients.flatten()[1:])

    return coefficients > median

phashes = []

for path in tqdm(df_clean["local_path"]):
    phashes.append(perceptual_hash(path))

phashes = np.array(phashes)

print("Görüntü sayısı:", len(phashes))
print("Hash boyutu:", phashes.shape)


# In[23]:


hash_vectors = phashes.reshape(len(phashes), -1)

similar_pairs = []
threshold = 4

for i in tqdm(range(len(hash_vectors) - 1)):
    distances = np.count_nonzero(
        hash_vectors[i + 1:] != hash_vectors[i],
        axis=1
    )

    matches = np.where(distances <= threshold)[0]

    for j in matches:
        similar_pairs.append(
            (i, i + 1 + j, int(distances[j]))
        )

print("Benzer görüntü çifti sayısı:", len(similar_pairs))


# In[24]:


pairs_df = pd.DataFrame(
    similar_pairs,
    columns=["image_1", "image_2", "distance"]
)

labels = df_clean["Class"].to_numpy()

pairs_df["class_1"] = labels[pairs_df["image_1"]]
pairs_df["class_2"] = labels[pairs_df["image_2"]]

print("Hamming mesafesi dağılımı:")
print(pairs_df["distance"].value_counts().sort_index())

print("\nAynı sınıftaki çiftler:",
      (pairs_df["class_1"] == pairs_df["class_2"]).sum())

print("Farklı sınıflardaki çiftler:",
      (pairs_df["class_1"] != pairs_df["class_2"]).sum())


# In[29]:


sample_pairs = pairs_df[
    pairs_df["distance"] == 0
].sample(5, random_state=42)

fig, axes = plt.subplots(5, 2, figsize=(8, 16))

for row, (_, pair) in enumerate(sample_pairs.iterrows()):
    for col, index in enumerate(
        [pair["image_1"], pair["image_2"]]
    ):
        item = df_clean.iloc[int(index)]

        with Image.open(item["local_path"]) as img:
            axes[row, col].imshow(img.convert("L"), cmap="gray")

        axes[row, col].set_title(item["image_id"])
        axes[row, col].axis("off")

plt.suptitle("Benzer Görüntü Çiftleri")
plt.tight_layout()
plt.show()


# In[57]:


n = len(df_clean)

filtered_pairs = pairs_df[pairs_df["distance"] <= 2]

graph = coo_matrix(
    (
        np.ones(len(filtered_pairs)),
        (filtered_pairs["image_1"], filtered_pairs["image_2"])
    ),
    shape=(n, n)
).tocsr()

n_groups, group_ids = connected_components(
    graph, directed=False
)

group_sizes = pd.Series(group_ids).value_counts()

print("Toplam grup sayısı:", n_groups)
print("Tek görüntülü grup sayısı:", (group_sizes == 1).sum())
print("En büyük grup:", group_sizes.max())

display(group_sizes.head(10))


# In[58]:


df_clean = df_clean.copy()
df_clean["group_id"] = group_ids

group_distribution = pd.crosstab(
    df_clean["group_id"],
    df_clean["Class"]
)

group_distribution["Toplam"] = group_distribution.sum(axis=1)

mixed_groups = (
    group_distribution.drop(columns="Toplam") > 0
).sum(axis=1) > 1

print("Birden fazla sınıf içeren grup sayısı:",
      mixed_groups.sum())

display(
    group_distribution.sort_values(
        "Toplam", ascending=False
    ).head(10)
)


# ## 8. Veri Setinin Bölünmesi

# In[60]:


split_path = PROJECT_DIR / "data" / "splits.csv"

if split_path.exists():
    saved_split = pd.read_csv(split_path)

    columns = ["image_id", "Class", "target", "group_id"]

    pd.testing.assert_frame_equal(
        df_clean[columns].reset_index(drop=True),
        saved_split[columns].reset_index(drop=True),
        check_dtype=False
    )

    df_clean["split"] = saved_split["split"].to_numpy()

else:
    splitter = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=42
    )

    df_clean["fold"] = -1

    for fold, (_, indices) in enumerate(
        splitter.split(
            df_clean,
            df_clean["target"],
            groups=df_clean["group_id"]
        )
    ):
        df_clean.loc[df_clean.index[indices], "fold"] = fold

    df_clean["split"] = "train"

    df_clean.loc[df_clean["fold"].isin([14, 15, 16]), "split"] = "val"
    df_clean.loc[df_clean["fold"].isin([17, 18, 19]), "split"] = "test"

display(df_clean["split"].value_counts())

display(
    df_clean["split"].value_counts(normalize=True)
    .mul(100).round(2)
)


# In[61]:


display(pd.crosstab(df_clean["Class"], df_clean["split"]))

display(
    pd.crosstab(
        df_clean["Class"],
        df_clean["split"],
        normalize="columns"
    ).mul(100).round(2)
)

group_overlap = (
    df_clean.groupby("group_id")["split"].nunique() > 1
).sum()

print("Ortak grup sayısı:", group_overlap)


# In[ ]:


df_clean["relative_path"] = df_clean["local_path"].apply(
    lambda path: Path(path).relative_to(DATASET_DIR).as_posix()
)

split_columns = [
    "image_id",
    "relative_path",
    "Class",
    "target",
    "group_id",
    "split"
]

split_path = PROJECT_DIR / "data" / "splits.csv"
split_data = df_clean[split_columns].reset_index(drop=True)

if split_path.exists():
    saved_split = pd.read_csv(split_path)

    pd.testing.assert_frame_equal(
        saved_split, split_data, check_dtype=False
    )

    print("Mevcut veri bölümü doğrulandı.")
else:
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_data.to_csv(split_path, index=False)

    print("Veri bölümü kaydedildi.")

print("Görüntü sayısı:", len(split_data))


# ## 9. Veri Hazırlama

# In[32]:


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# In[33]:


class KidneyDataset(Dataset):
    def __init__(self, dataframe, root_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = self.root_dir / row["relative_path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        label = int(row["target"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# In[8]:


split_df = pd.read_csv(PROJECT_DIR / "data" / "splits.csv")

train_df = split_df[split_df["split"] == "train"]
val_df = split_df[split_df["split"] == "val"]
test_df = split_df[split_df["split"] == "test"]

train_dataset = KidneyDataset(
    train_df, DATASET_DIR, train_transform
)

val_dataset = KidneyDataset(
    val_df, DATASET_DIR, eval_transform
)

test_dataset = KidneyDataset(
    test_df, DATASET_DIR, eval_transform
)

print("Eğitim:", len(train_dataset))
print("Doğrulama:", len(val_dataset))
print("Test:", len(test_dataset))


# In[9]:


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

print("Eğitim batch sayısı:", len(train_loader))
print("Doğrulama batch sayısı:", len(val_loader))
print("Test batch sayısı:", len(test_loader))


# ## 10. Eğitim Ayarları

# In[15]:


class_counts = train_df["target"].value_counts().sort_index()

class_weights = len(train_df) / (4 * class_counts)

class_weights = torch.tensor(
    class_weights.to_numpy(),
    dtype=torch.float32
).to(device)

print("Sınıf ağırlıkları:", class_weights)


# In[16]:


criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Kayıp fonksiyonu:", criterion)
print("Optimizasyon:", type(optimizer).__name__)
print("Öğrenme oranı:", optimizer.param_groups[0]["lr"])


# In[17]:


seeds = [0, 1, 2]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(seeds[0])

print("Seed değerleri:", seeds)
print("Aktif seed:", seeds[0])


# ## 11. Temel Modeller

# In[29]:


majority_model = DummyClassifier(strategy="most_frequent")

X_train_dummy = np.zeros((len(train_df), 1))
X_val_dummy = np.zeros((len(val_df), 1))

majority_model.fit(X_train_dummy, train_df["target"])

majority_pred = majority_model.predict(X_val_dummy)

majority_accuracy = accuracy_score(
    val_df["target"], majority_pred
)

majority_f1 = f1_score(
    val_df["target"], majority_pred, average="macro"
)

print("Accuracy:", round(majority_accuracy, 4))
print("Macro F1:", round(majority_f1, 4))


# In[30]:


def extract_features(dataframe):
    features = []

    for path in tqdm(dataframe["relative_path"]):
        with Image.open(DATASET_DIR / path) as img:
            img = img.convert("L").resize((32, 32))
            features.append(np.asarray(img).flatten() / 255.0)

    return np.array(features, dtype=np.float32)

X_train = extract_features(train_df)
X_val = extract_features(val_df)

y_train = train_df["target"].to_numpy()
y_val = val_df["target"].to_numpy()

print(X_train.shape)
print(X_val.shape)


# In[31]:


lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_val)

lr_accuracy = accuracy_score(y_val, lr_pred)
lr_f1 = f1_score(y_val, lr_pred, average="macro")

print("Accuracy:", round(lr_accuracy, 4))
print("Macro F1:", round(lr_f1, 4))


# In[32]:


display(pd.DataFrame(
    confusion_matrix(y_val, lr_pred),
    index=["Cyst", "Normal", "Stone", "Tumor"],
    columns=["Cyst", "Normal", "Stone", "Tumor"]
))


# ## 12. Veri Sızıntısı Kontrolü

# In[62]:


split_values = df_clean["split"].to_numpy()

cross_pairs = pairs_df[
    split_values[pairs_df["image_1"].to_numpy()] !=
    split_values[pairs_df["image_2"].to_numpy()]
]

print("Farklı bölümlerdeki benzer çiftler:", len(cross_pairs))

display(cross_pairs["distance"].value_counts().sort_index())


# In[25]:


graph_4 = coo_matrix(
    (
        np.ones(len(pairs_df)),
        (pairs_df["image_1"], pairs_df["image_2"])
    ),
    shape=(len(df_clean), len(df_clean))
).tocsr()

n_groups_4, group_ids_4 = connected_components(
    graph_4, directed=False
)

group_sizes_4 = pd.Series(group_ids_4).value_counts()

print("Toplam grup sayısı:", n_groups_4)
print("En büyük grup:", group_sizes_4.max())

display(group_sizes_4.head(10))


# In[26]:


splitter_4 = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=42
)

folds_4 = np.zeros(len(df_clean), dtype=int)

for fold, (_, indices) in enumerate(
    splitter_4.split(
        df_clean,
        df_clean["target"],
        groups=group_ids_4
    )
):
    folds_4[indices] = fold

split_check = pd.DataFrame({
    "Class": df_clean["Class"].to_numpy(),
    "split": np.select(
        [
            np.isin(folds_4, [14, 15, 16]),
            np.isin(folds_4, [17, 18, 19])
        ],
        ["val", "test"],
        default="train"
    )
})

display(pd.crosstab(
    split_check["Class"],
    split_check["split"],
    margins=True
))


# In[27]:


saved_split = pd.read_csv(
    PROJECT_DIR / "data" / "splits.csv"
)

pd.testing.assert_frame_equal(
    df_clean[["image_id", "Class", "target"]].reset_index(drop=True),
    saved_split[["image_id", "Class", "target"]].reset_index(drop=True),
    check_dtype=False
)

original_splits = saved_split["split"].to_numpy()

cross_pairs_4 = pairs_df[
    original_splits[pairs_df["image_1"].to_numpy()] !=
    original_splits[pairs_df["image_2"].to_numpy()]
]

samples = cross_pairs_4.sample(6, random_state=42)

fig, axes = plt.subplots(6, 2, figsize=(8, 18))

for row, (_, pair) in enumerate(samples.iterrows()):
    for col, index in enumerate(
        [pair["image_1"], pair["image_2"]]
    ):
        index = int(index)
        item = df_clean.iloc[index]

        with Image.open(item["local_path"]) as img:
            axes[row, col].imshow(img.convert("L"), cmap="gray")

        axes[row, col].set_title(
            f"{item['Class']} - {original_splits[index]}"
        )
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()


# In[29]:


i = pairs_df["image_1"].to_numpy()
j = pairs_df["image_2"].to_numpy()

bad_indices = np.unique(np.concatenate([
    i[(original_splits[i] == "test") &
      (original_splits[j] != "test")],

    j[(original_splits[j] == "test") &
      (original_splits[i] != "test")]
]))

filtered_test_df = saved_split[
    (saved_split["split"] == "test") &
    (~saved_split.index.isin(bad_indices))
].copy()

display(filtered_test_df["Class"].value_counts())

print("Original test:", 1806)
print("Filtered test:", len(filtered_test_df))


# In[30]:


filtered_test_df.to_csv(
    PROJECT_DIR / "data" / "filtered_test.csv",
    index=False
)


# ## 13. Eğitim ve Değerlendirme

# In[18]:


def train_one_epoch(model, loader, criterion, optimizer, return_f1=False):
    model.train()
    total_loss = 0
    total_weight = 0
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

        if return_f1:
            predictions.extend(outputs.detach().argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    train_loss = total_loss / total_weight

    if return_f1:
        train_f1 = f1_score(targets, predictions, average="macro")
        return train_loss, train_f1

    return train_loss


# In[20]:


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    total_weight = 0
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

            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    accuracy = accuracy_score(targets, predictions)
    macro_f1 = f1_score(targets, predictions, average="macro")

    return total_loss / total_weight, accuracy, macro_f1


# ## 14. Hiperparametre Arama

# In[21]:


search_configs = [
    {"lr": 0.001, "dropout": 0.0},
    {"lr": 0.001, "dropout": 0.3},
    {"lr": 0.0001, "dropout": 0.0},
    {"lr": 0.0001, "dropout": 0.3}
]

search_seed = 0
search_epochs = 10


# In[45]:


import time

search_path = PROJECT_DIR / "results" / "cnn_hyperparameter_search.csv"

train_models = False

if not train_models and not search_path.is_file():
    raise FileNotFoundError(search_path)

if search_path.exists():
    search_df = pd.read_csv(search_path)

else:
    search_results = []

    for config in search_configs:
        set_seed(search_seed)

        model = KidneyCNN(dropout=config["dropout"]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=config["lr"])

        best_f1 = -1
        start_time = time.time()

        for epoch in range(search_epochs):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer
            )

            val_loss, val_accuracy, val_f1 = evaluate(
                model, val_loader, criterion
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_accuracy = val_accuracy
                best_epoch = epoch + 1

            print(
                f"LR: {config['lr']} | "
                f"Dropout: {config['dropout']} | "
                f"Epoch: {epoch + 1}/{search_epochs} | "
                f"Val F1: {val_f1:.4f}"
            )

        search_results.append({
            "lr": config["lr"],
            "dropout": config["dropout"],
            "best_epoch": best_epoch,
            "val_accuracy": best_accuracy,
            "val_f1": best_f1,
            "time_min": (time.time() - start_time) / 60
        })

    search_df = pd.DataFrame(search_results)
    search_df.to_csv(search_path, index=False)

search_df = search_df.sort_values("val_f1", ascending=False)

search_df


# ## 15. CNN Eğitimi

# In[24]:


best_config = search_df.iloc[0]

best_lr = float(best_config["lr"])
best_dropout = float(best_config["dropout"])

print("En iyi öğrenme oranı:", best_lr)
print("En iyi dropout:", best_dropout)


# In[44]:


max_epochs = 30
patience = 5

result_path = PROJECT_DIR / "results" / "cnn_final_results.csv"

required_files = [result_path]

for seed in seeds:
    required_files.append(
        PROJECT_DIR / "models" / f"cnn_final_seed{seed}.pth"
    )
    required_files.append(
        PROJECT_DIR / "results" / f"cnn_final_seed{seed}_history.csv"
    )

if not train_models and not all(path.is_file() for path in required_files):
    raise RuntimeError("Eğitim dosyaları eksik.")

if all(path.exists() for path in required_files):
    cnn_results_df = pd.read_csv(result_path)

elif any(path.exists() for path in required_files):
    raise RuntimeError("Eğitim dosyaları eksik. Mevcut dosyaları kontrol edin.")

else:
    cnn_results = []

    for seed in seeds:
        set_seed(seed)

        model = KidneyCNN(dropout=best_dropout).to(device)
        optimizer = optim.Adam(model.parameters(), lr=best_lr)

        best_f1 = -1.0
        counter = 0
        history = []
        start_time = time.time()

        for epoch in range(max_epochs):
            train_loss, train_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer,
                return_f1=True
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
                f"Seed: {seed} | Epoch: {epoch + 1}/{max_epochs} | "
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
                    PROJECT_DIR / "models" / f"cnn_final_seed{seed}.pth"
                )
            else:
                counter += 1

            if counter >= patience:
                print("Erken durdurma")
                break

        pd.DataFrame(history).to_csv(
            PROJECT_DIR / "results" / f"cnn_final_seed{seed}_history.csv",
            index=False
        )

        cnn_results.append({
            "seed": seed,
            "lr": best_lr,
            "dropout": best_dropout,
            "best_epoch": best_epoch,
            "total_epochs": len(history),
            "val_accuracy": best_accuracy,
            "val_f1": best_f1,
            "time_min": (time.time() - start_time) / 60
        })

    cnn_results_df = pd.DataFrame(cnn_results)
    cnn_results_df.to_csv(result_path, index=False)

cnn_results_df


# ## 16. CNN Sonuçları

# In[24]:


cnn_results = pd.read_csv(
    PROJECT_DIR / "results" / "cnn_final_results.csv"
)

cnn_results


# ### Ortalama ve Standart Sapma

# In[25]:


cnn_summary = cnn_results[
    ["val_accuracy", "val_f1", "total_epochs", "time_min"]
].agg(["mean", "std"])

cnn_summary


# ### Sonuçların Kaydedilmesi

# In[26]:


cnn_summary.to_csv(
    PROJECT_DIR / "results" / "cnn_final_summary.csv"
)


# ## 17. Eğitim Grafikleri
# ### Loss Grafikleri

# In[27]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, seed in zip(axes, seeds):
    history = pd.read_csv(
        PROJECT_DIR / "results" / f"cnn_final_seed{seed}_history.csv"
    )

    ax.plot(history["epoch"], history["train_loss"],
            label="Training Loss")

    ax.plot(history["epoch"], history["val_loss"],
            label="Validation Loss")

    ax.set_title(f"CNN - Seed {seed}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "cnn_final_loss_curves.png",
    dpi=300
)

plt.show()


# ### Macro-F1 Grafiği

# In[28]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, seed in zip(axes, seeds):
    history = pd.read_csv(
        PROJECT_DIR / "results" / f"cnn_final_seed{seed}_history.csv"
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

    ax.set_title(f"Seed {seed}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "cnn_final_f1_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ## 18. Model Karşılaştırması

# In[33]:


comparison = pd.DataFrame({
    "model": ["Majority", "Logistic Regression", "CNN"],
    "val_accuracy": [
        majority_accuracy,
        lr_accuracy,
        cnn_summary.loc["mean", "val_accuracy"]
    ],
    "val_f1": [
        majority_f1,
        lr_f1,
        cnn_summary.loc["mean", "val_f1"]
    ],
    "val_accuracy_std": [
        np.nan,
        np.nan,
        cnn_summary.loc["std", "val_accuracy"]
    ],
    "val_f1_std": [
        np.nan,
        np.nan,
        cnn_summary.loc["std", "val_f1"]
    ]
})

comparison


# ### Performans Grafiği

# In[34]:


ax = comparison.set_index("model")[
    ["val_accuracy", "val_f1"]
].plot(
    kind="bar",
    figsize=(9, 5),
    width=0.65
)

ax.set_title("Validation Performance Comparison")
ax.set_xlabel("Model")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.legend(["Accuracy", "Macro-F1"])
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "baseline_cnn_final_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ## 19. Test Değerlendirmesi

# In[35]:


test_results = []

for seed in seeds:
    model = KidneyCNN(dropout=best_dropout).to(device)

    model.load_state_dict(
        torch.load(
            PROJECT_DIR / "models" / f"cnn_final_seed{seed}.pth",
            map_location=device,
            weights_only=True
        )
    )

    test_loss, test_accuracy, test_f1 = evaluate(
        model, test_loader, criterion
    )

    test_results.append({
        "seed": seed,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_f1": test_f1
    })

cnn_test_results = pd.DataFrame(test_results)

cnn_test_results.to_csv(
    PROJECT_DIR / "results" / "cnn_final_test_results.csv",
    index=False
)

cnn_test_results


# In[36]:


cnn_test_summary = cnn_test_results[
    ["test_loss", "test_accuracy", "test_f1"]
].agg(["mean", "std"])

cnn_test_summary.to_csv(
    PROJECT_DIR / "results" / "cnn_final_test_summary.csv"
)

cnn_test_summary


# ## 20. Hata Analizi

# ### Karışıklık Matrisi

# In[37]:


best_seed = int(
    cnn_results.loc[cnn_results["val_f1"].idxmax(), "seed"]
)

model = KidneyCNN(dropout=best_dropout).to(device)

model.load_state_dict(
    torch.load(
        PROJECT_DIR / "models" / f"cnn_final_seed{best_seed}.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

predictions = []
targets = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))

        predictions.extend(outputs.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())

class_names = ["Cyst", "Normal", "Stone", "Tumor"]

cm = confusion_matrix(targets, predictions, labels=[0, 1, 2, 3])

fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(cm, cmap="Blues")
fig.colorbar(im, ax=ax)

ax.set_xticks(range(4), class_names)
ax.set_yticks(range(4), class_names)

for i in range(4):
    for j in range(4):
        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black"
        )

ax.set_xlabel("Tahmin Edilen Sınıf")
ax.set_ylabel("Gerçek Sınıf")
ax.set_title(f"CNN Karışıklık Matrisi - Seed {best_seed}")

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "cnn_final_confusion_matrix.png",
    dpi=300
)

plt.show()


# ### Yanlış Sınıflandırılan Görüntüler

# In[38]:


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
    image_path = DATASET_DIR / test_df.iloc[idx]["relative_path"]

    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(
        f"Gerçek: {class_names[targets[idx]]}\n"
        f"Tahmin: {class_names[predictions[idx]]}"
    )

plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "results" / "cnn_final_misclassified.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ### Sınıf Bazlı Performans

# In[39]:


from sklearn.metrics import classification_report

report = classification_report(
    targets,
    predictions,
    labels=[0, 1, 2, 3],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

class_report = pd.DataFrame(report).T

class_report.to_csv(
    PROJECT_DIR / "results" / "cnn_final_classification_report.csv"
)

class_report.round(4)


 # ## 21. Baseline Test Değerlendirmesi

# In[40]:
RESULTS_DIR = PROJECT_DIR / "results"

X_test = extract_features(test_df)
y_test = test_df["target"].to_numpy()

baseline_records = []

for seed in [0, 1, 2]:

    models = {
        "Majority": DummyClassifier(
            strategy="most_frequent",
            random_state=seed
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed
        )
    }

    for name, model in models.items():

        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        baseline_records.append({
            "model": name,
            "seed": seed,
            "val_accuracy": accuracy_score(y_val, val_pred),
            "val_f1": f1_score(y_val, val_pred, average="macro"),
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_f1": f1_score(y_test, test_pred, average="macro")
        })

        print(name, "| Seed:", seed, "| Tamamlandı")

baseline_results = pd.DataFrame(baseline_records)

baseline_results.round(4)

# %%
baseline_results.to_csv(
    RESULTS_DIR / "baseline_results.csv",
    index=False
)

baseline_test_results = baseline_results[
    ["model", "seed", "test_accuracy", "test_f1"]
]

baseline_test_results.to_csv(
    RESULTS_DIR / "baseline_test_results.csv",
    index=False
)

baseline_summary = baseline_results.groupby("model")[
    ["val_accuracy", "val_f1", "test_accuracy", "test_f1"]
].agg(["mean", "std"])

print("Sonuç klasörü:", RESULTS_DIR)

baseline_summary.round(4)



# ## 22. Ek Test Değerlendirmesi

# In[ ]:


filtered_dataset = KidneyDataset(
    filtered_test_df, DATASET_DIR, eval_transform
)

filtered_loader = DataLoader(
    filtered_dataset,
    batch_size=32,
    shuffle=False
)

filtered_results = []

for seed in [0, 1, 2]:
    model_filtered = KidneyCNN(dropout=0.3).to(device)

    model_filtered.load_state_dict(
        torch.load(
            PROJECT_DIR / "models" / f"cnn_final_seed{seed}.pth",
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
        "seed": seed,
        "test_accuracy": accuracy_score(targets, predictions),
        "test_f1": f1_score(targets, predictions, average="macro")
    })

cnn_filtered_results = pd.DataFrame(filtered_results)

cnn_filtered_results.to_csv(
    PROJECT_DIR / "results" / "cnn_filtered_test_results.csv",
    index=False
)

display(cnn_filtered_results)
display(cnn_filtered_results[["test_accuracy", "test_f1"]].agg(["mean", "std"]))

