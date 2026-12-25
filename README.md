# KidneyVision AI

## Proje Hakkında

Bu proje, FET312 Derin Öğrenme dersi kapsamında KidneyScan grubu tarafından hazırlanmıştır. Böbrek BT görüntülerinin dört farklı sınıfa ayrılması ve sıfırdan eğitilen CNN ile MobileNetV2 modellerinin performanslarının karşılaştırılması amaçlanmaktadır.

## Veri Seti

[CT Kidney Dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

Sınıflar:

- Cyst
- Normal
- Stone
- Tumor

Orijinal veri setinde 12.446 görüntü bulunmaktadır. SHA-256 kontrolü sonucunda tekrarlanan 517 görüntü çıkarılmış ve toplam 11.929 görüntü kullanılmıştır.

| Veri Bölümü | Görüntü Sayısı |
|---|---:|
| Eğitim | 8344 |
| Doğrulama | 1779 |
| Test | 1806 |
| Toplam | 11929 |

Benzer görüntülerin farklı veri bölümlerine dağılmasını azaltmak için perceptual hash tabanlı gruplama ve StratifiedGroupKFold uygulanmıştır.

Veri bölümleri arasında ortak grup bulunmamaktadır. Ancak hasta kimlikleri bulunmadığından hasta bazlı veri ayrımı garanti edilememektedir.

Veri bölümleri `data/splits.csv` dosyasında saklanmaktadır.

## Modeller

- Majority Classifier
- Logistic Regression
- Model A: CNN
- Model B1: MobileNetV2 Frozen Backbone
- Model B2: MobileNetV2 Partial Fine-Tuning
- Model B3: MobileNetV2 Full Fine-Tuning

## Temel Modeller

Majority Classifier, eğitim kümesindeki en sık görülen sınıfı tahmin etmektedir.

Logistic Regression için görüntüler gri tonlamaya dönüştürülmüş ve 32 × 32 piksel boyutuna ölçeklendirilmiştir. Piksel değerleri 255'e bölünerek normalize edilmiştir.

- Class Weight: Balanced
- Max Iterations: 1000
- Seeds: 0, 1, 2

Her iki temel model üç farklı seed ile değerlendirilmiştir.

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

- Görüntü boyutu: 224 × 224
- Batch Size: 32
- Optimizer: Adam
- Learning Rate: 0.001
- Dropout: 0.3
- Maksimum Epoch: 30
- Early Stopping Patience: 5
- Seeds: 0, 1, 2
- Loss: Weighted Cross-Entropy

## MobileNetV2 Eğitim Senaryoları

MobileNetV2 modeli IMAGENET1K_V2 ağırlıklarıyla başlatılmıştır.

| Model | Eğitim Senaryosu | Learning Rate |
|---|---|---:|
| B1 | Frozen Backbone | 0.001 |
| B2 | Partial Fine-Tuning | 0.0001 |
| B3 | Full Fine-Tuning | 0.0001 |

- B1: Özellik çıkarıcı katmanlar dondurulmuştur.
- B2: Son dört özellik çıkarıcı blok eğitime açılmıştır.
- B3: Tüm model parametreleri eğitime açılmıştır.

Her senaryo üç farklı seed ile değerlendirilmiştir. B2 ve B3 eğitimleri, her seed için en iyi B1 ağırlıklarından bağımsız olarak başlatılmıştır.

## Doğrulama Sonuçları

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Majority | 42.16 ± 0.00 | 14.83 ± 0.00 |
| Logistic Regression | 87.97 ± 0.00 | 84.41 ± 0.00 |
| CNN | 88.53 ± 0.98 | 86.23 ± 0.88 |
| B1 | 77.50 ± 0.18 | 71.23 ± 0.82 |
| B2 | **96.91 ± 0.30** | **96.28 ± 0.48** |
| B3 | 96.03 ± 0.42 | 95.15 ± 0.29 |

Doğrulama Macro-F1 sonucuna göre B2, ana karşılaştırma modeli olarak seçilmiştir.

## Nihai Test Sonuçları

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Majority | 41.53 ± 0.00 | 14.67 ± 0.00 |
| Logistic Regression | 80.95 ± 0.00 | 78.87 ± 0.00 |
| CNN | 82.93 ± 5.17 | 79.50 ± 5.06 |
| B1 | 72.81 ± 0.53 | 70.81 ± 0.53 |
| B2 | 91.09 ± 0.69 | 89.23 ± 1.01 |
| B3 | **94.59 ± 3.30** | **93.41 ± 3.56** |

Sonuçlar yerel geliştirme ortamında gerçekleştirilen deneylere aittir.

Tüm nihai modeller 0, 1 ve 2 numaralı seed değerleriyle değerlendirilmiştir. Sonuçlar ortalama ± standart sapma olarak raporlanmıştır.

Majority Classifier ve Logistic Regression modelleri kullanılan deterministik yapılandırmalar nedeniyle üç farklı seed ile aynı sonuçları vermiştir. Bu nedenle standart sapmaları 0.00'dır.

B2, CNN modeline göre 9.73 yüzde puan daha yüksek Macro-F1 elde etmiştir. B3 test setinde en yüksek performansı göstermiştir. Ancak model seçimi doğrulama sonuçlarına göre yapıldığından ana karşılaştırmada B2 kullanılmıştır.

## Ek Test Değerlendirmesi

Veri sızıntısı riskini incelemek amacıyla Hamming uzaklığı en fazla 4 olan benzer görüntüler taranmıştır.

Eğitim veya doğrulama görüntüleriyle benzerliği tespit edilen 438 test görüntüsü çıkarılmıştır. Kalan 1368 görüntü, kayıtlı model ağırlıkları kullanılarak yeniden eğitim yapılmadan değerlendirilmiştir.

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| CNN | 82.46 ± 5.90 | 78.99 ± 5.57 |
| B1 | 70.00 ± 0.69 | 68.94 ± 0.57 |
| B2 | 88.94 ± 0.37 | 86.99 ± 0.65 |
| B3 | **93.18 ± 4.21** | **91.87 ± 4.34** |

B2'nin CNN'e göre performans avantajı ek değerlendirmede de devam etmiştir. Ancak hasta düzeyinde bağımsızlık garanti edilememektedir.

## Model Parametreleri ve Eğitim Süreleri

| Model | Eğitilebilir Parametre | Eğitim Süresi (dk) |
|---|---:|---:|
| CNN | 93.764 | 82.33 |
| B1 | 5.124 | 10.73 |
| B2 | 1.531.204 | 38.79 |
| B3 | 2.228.996 | 44.36 |

CNN eğitim süresi yalnızca seed 2 için kaydedilmiştir. MobileNetV2 süreleri üç deneyin ortalamasıdır. B2 ve B3 sürelerine B1 eğitimi dahildir.

## Proje Yapısı

- `data/`: Veri bölümleri
- `notebooks/`: Model geliştirme ve eğitim
- `notebooks/colab/`: Google Colab uyumlu nihai notebook ve Python dosyaları
- `models/`: Model ağırlıkları
- `results/`: Sonuçlar ve grafikler
- `reports/`: Nihai proje raporu (PDF) ve sunum dosyası (PPTX)
- `requirements.txt`: Python kütüphaneleri
- `environment.txt`: Geliştirme ortamı bilgileri

Ham veri seti ve model ağırlıkları henüz GitHub deposuna dahil edilmemiştir. Veri seti ve kayıtlı model ağırlıkları Google Drive arşivi üzerinden erişilebilir.

## Kurulum

Gerekli Python kütüphanelerinin kurulumu:

    pip install -r requirements.txt

## Google Colab

- [Model A - CNN](https://colab.research.google.com/drive/1mOzD5-klZUrevdj1bVVxJ_DUVj_8Mrxr)
- [Model B - MobileNetV2](https://colab.research.google.com/drive/1r3SXLiGkC17wKPl87_H8qOPQOKzrGwzT)
- [Veri Seti ve Model Ağırlıkları](https://drive.google.com/file/d/1UCCTOtsUfvRA0Vcqqd8-TtOkdk9EawBm/view?usp=sharing)

Her iki notebook'un önceki sürümü Google Colab üzerinde Tesla T4 GPU kullanılarak kontrol edilmiştir.

1. Üniversite hesabınızla Google Colab ve Google Drive'a giriş yapın.
2. Google Colab üzerinde T4 GPU çalışma ortamını etkinleştirin.
3. KidneyVision-Colab.zip arşivini indirin ve Google Drive hesabınızın MyDrive ana dizinine aynı dosya adıyla yükleyin.
4. Google Drive bağlantısı ve arşiv çıkarma hücresini çalıştırın.
5. Kayıtlı ağırlıklarla değerlendirme yapmak için `train_models = False` ayarını kullanın.
6. Önce Model A, ardından Model B notebook dosyasını çalıştırın.

Arşiv dosyası veri setini, kayıtlı model ağırlıklarını ve deney sonuçlarını içermektedir.

Colab üzerinde derin öğrenme modelleri yeniden eğitilmeden kayıtlı ağırlıklarla değerlendirilmiştir. Farklı yazılım ve donanım ortamları nedeniyle küçük sayısal farklılıklar oluşabilmektedir.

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
- Python 3.12.16
- PyTorch 2.7.1
- TorchVision 0.22.1
- NVIDIA GeForce RTX 4050 Laptop GPU

## Google Colab Ortamı

- Python 3.13
- NVIDIA Tesla T4 GPU
- CUDA

## Proje Ekibi

- Kamar Aljabouli – 23040301016
- Hebatullah Alsaleh – 23040301126

Grup adı: KidneyScan

## Proje Durumu

- Veri hazırlama: Tamamlandı
- Temel modellerin üç seed ile değerlendirilmesi: Tamamlandı
- CNN eğitimi: Tamamlandı
- MobileNetV2 eğitimi: Tamamlandı
- Test ve hata analizi: Tamamlandı
- Ek test değerlendirmesi: Tamamlandı
- Model karşılaştırmaları: Tamamlandı
- Google Colab uyumluluk kontrolü: Önceki sürümde tamamlandı, güncel temel model değerlendirmesi için tekrar kontrol edilecek.