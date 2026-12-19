# KidneyVision AI

## Proje Hakkında

Bu projede böbrek BT görüntülerinin dört farklı sınıfa ayrılması ve CNN ile MobileNetV2 modellerinin performanslarının karşılaştırılması amaçlanmaktadır.

## Veri Seti

[CT Kidney Dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

Sınıflar:

- Cyst
- Normal
- Stone
- Tumor

Orijinal veri setinde 12446 görüntü bulunmaktadır. Tekrarlanan 517 görüntü çıkarıldıktan sonra toplam 11929 görüntü kullanılmıştır.

| Veri Bölümü | Görüntü Sayısı |
|---|---:|
| Eğitim | 8344 |
| Doğrulama | 1779 |
| Test | 1806 |
| Toplam | 11929 |

Benzer görüntülerin farklı veri bölümlerine dağılmasını azaltmak için perceptual hash tabanlı gruplama uygulanmıştır.

Veri bölümleri arasında ortak grup bulunmamaktadır. Ancak hasta kimlikleri bulunmadığından hasta bazlı veri ayrımı garanti edilememektedir.

Veri bölümleri `data/splits.csv` dosyasında saklanmaktadır.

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

En yüksek doğrulama Macro-F1 değerine göre 0.001 öğrenme oranı ve 0.3 dropout seçilmiştir.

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

## MobileNetV2 Eğitim Senaryoları

- B1: Özellik çıkarıcı katmanlar dondurulmuştur.
- B2: Son dört özellik çıkarıcı blok eğitime açılmıştır.
- B3: Tüm model parametreleri eğitime açılmıştır.

Her senaryo üç farklı seed ile değerlendirilmiştir.

## Nihai Test Sonuçları

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Majority | 41.53 | 14.67 |
| Logistic Regression | 80.95 | 78.87 |
| CNN | 82.93 | 79.50 |
| B1 | 72.81 | 70.81 |
| B2 | 91.09 | 89.23 |
| B3 | 94.59 | 93.41 |

Sonuçlar yerel geliştirme ortamında gerçekleştirilen deneylere aittir.

Derin öğrenme modelleri için üç farklı seed üzerinden ortalama ve standart sapma hesaplanmıştır.

Doğrulama Macro-F1 sonucuna göre B2 en başarılı MobileNetV2 senaryosudur. B3 ise test setinde en yüksek performansı göstermiştir.

## Proje Yapısı

- data/: Veri bölümleri
- notebooks/: Model geliştirme ve eğitim
- models/: Model ağırlıkları
- results/: Sonuçlar ve grafikler
- reports/: Proje raporu
- requirements.txt: Python kütüphaneleri
- environment.txt: Geliştirme ortamı bilgileri

Ham veri seti ve model ağırlıkları GitHub deposuna dahil edilmemiştir.

## Kurulum

Gerekli Python kütüphanelerinin kurulumu:

    pip install -r requirements.txt

## Google Colab

- [Model A - CNN](https://colab.research.google.com/drive/1mOzD5-klZUrevdj1bVVxJ_DUVj_8Mrxr)
- [Model B - MobileNetV2](https://colab.research.google.com/drive/1r3SXLiGkC17wKPl87_H8qOPQOKzrGwzT)
- [Veri Seti ve Model Ağırlıkları](https://drive.google.com/file/d/1UCCTOtsUfvRA0Vcqqd8-TtOkdk9EawBm/view?usp=sharing)

Her iki notebook Google Colab üzerinde Tesla T4 GPU kullanılarak kontrol edilmiştir.

1. Google Colab üzerinde T4 GPU çalışma ortamını etkinleştirin.
2. KidneyVision-Colab.zip arşivini indirin ve kendi Google Drive hesabınızın MyDrive ana dizinine aynı dosya adıyla yükleyin.
3. Google Drive bağlantısı ve arşiv çıkarma hücresini çalıştırın.
4. Yukarıdaki bağlantıdan Model A notebook dosyasını çalıştırın.
5. Yukarıdaki bağlantıdan Model B notebook dosyasını çalıştırın.

Arşiv dosyası veri setini, kayıtlı model ağırlıklarını ve deney sonuçlarını içermektedir.

Colab üzerinde kayıtlı model ağırlıkları kullanılarak değerlendirme yapılmıştır. Derin öğrenme modelleri yeniden eğitilmemiştir.

Farklı yazılım ve donanım ortamları nedeniyle sonuçlarda küçük sayısal farklılıklar oluşabilmektedir.

## Değerlendirme Ölçütleri

- Accuracy
- Macro-F1
- Precision
- Recall
- Confusion Matrix
- Eğitim süresi
- Eğitilebilir parametre sayısı

Model seçimi doğrulama verileri üzerinden gerçekleştirilmiştir. Test verileri nihai değerlendirme için kullanılmıştır.

## Geliştirme Ortamı

- Visual Studio Code
- Ubuntu WSL
- Python 3.12
- PyTorch 2.7.1
- NVIDIA GeForce RTX 4050 Laptop GPU

## Google Colab Ortamı

- Python 3.13
- NVIDIA Tesla T4 GPU
- CUDA

## Proje Durumu

- Veri hazırlama: Tamamlandı
- CNN eğitimi: Tamamlandı
- MobileNetV2 eğitimi: Tamamlandı
- Test ve hata analizi: Tamamlandı
- Model karşılaştırmaları: Tamamlandı
- Google Colab uyumluluk kontrolü: Tamamlandı