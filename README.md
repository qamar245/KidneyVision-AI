
# KidneyVision AI

## Proje Hakkında

Bu projede böbrek BT görüntülerinin dört farklı sınıfa ayrılması
ve CNN ile MobileNetV2 modellerinin performanslarının
karşılaştırılması amaçlanmaktadır.

## Veri Seti

[CT Kidney Dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

Sınıflar:

- Cyst
- Normal
- Stone
- Tumor

Tekrarlanan 517 görüntü çıkarıldıktan sonra toplam 11929
görüntü kullanılmıştır.

| Veri Bölümü | Görüntü Sayısı |
|---|---:|
| Eğitim | 8344 |
| Doğrulama | 1779 |
| Test | 1806 |
| Toplam | 11929 |

Benzer görüntülerin farklı veri bölümlerine dağılmasını azaltmak
için perceptual hash tabanlı gruplama uygulanmıştır.

Hasta kimlikleri bulunmadığından hasta bazlı veri ayrımı
garanti edilememektedir.

Veri bölümleri data/splits.csv dosyasında saklanmaktadır.

## Modeller

- Majority Classifier
- Logistic Regression
- Model A: CNN
- Model B1: MobileNetV2 Frozen Backbone
- Model B2: MobileNetV2 Partial Fine-Tuning
- Model B3: MobileNetV2 Full Fine-Tuning

## CNN Hiperparametre Araması

Grid Search yöntemiyle dört farklı yapılandırma denenmiştir.

- Learning Rate: 0.001, 0.0001
- Dropout: 0.0, 0.3
- Epoch: 10
- Seed: 0
- Seçim ölçütü: Validation Macro-F1

| Learning Rate | Dropout | Validation Macro-F1 |
|---|---:|---:|
| 0.001 | 0.0 | 0.670113 |
| 0.001 | 0.3 | 0.673180 |
| 0.0001 | 0.0 | 0.482625 |
| 0.0001 | 0.3 | 0.481334 |

En yüksek doğrulama Macro-F1 değerine göre 0.001 öğrenme
oranı ve 0.3 dropout seçilmiştir.

## CNN Eğitim Ayarları

- Görüntü boyutu: 224 x 224
- Batch Size: 32
- Optimizer: Adam
- Learning Rate: 0.001
- Dropout: 0.3
- Maksimum Epoch: 30
- Early Stopping Patience: 5
- Seeds: 0, 1, 2
- Loss: Weighted Cross-Entropy

## Proje Yapısı

- data/: Veri hazırlama ve veri bölümleri
- notebooks/: Model geliştirme ve eğitim
- models/: Model ağırlıkları
- results/: Sonuçlar ve grafikler
- reports/: Proje raporu
- requirements.txt: Python kütüphaneleri

## Kurulum

Python ortamında gerekli kütüphaneler:

```bash
pip install -r requirements.txt
```

## Google Colab

1. GPU çalışma ortamını etkinleştirin.
2. Projeyi /content/KidneyVision-AI dizinine yerleştirin.
3. Kaggle veri setini indirin.
4. Veri setini data/raw dizinine yerleştirin.
5. Model ve sonuç klasörlerini oluşturun.
6. Model_A_CNN.ipynb dosyasını çalıştırın.
7. Model_B_MobileNetV2.ipynb dosyasını çalıştırın.

Colab uyumluluk testleri henüz tamamlanmamıştır.

## Değerlendirme

- Accuracy
- Macro-F1
- Precision
- Recall
- Confusion Matrix
- Eğitim süresi
- Eğitilebilir parametre sayısı

Derin öğrenme modellerinin sonuçları üç farklı seed
üzerinden ortalama ve standart sapma ile raporlanacaktır.

Model seçimi doğrulama verileri üzerinden yapılacaktır.
Test verileri nihai değerlendirme için kullanılacaktır.

## Geliştirme Ortamı

- Visual Studio Code
- Ubuntu WSL
- Python 3.12
- PyTorch 2.7.1
- NVIDIA GeForce RTX 4050 Laptop GPU

## Proje Durumu

Model eğitimi ve nihai değerlendirme çalışmaları devam etmektedir.