# Clifford-Dirac nokta bulutu bölütleme

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505907.svg)](https://doi.org/10.5281/zenodo.25505907)

Clifford cebiri Cl(3,0) ve ayrık Dirac operatörü üzerine kurulu, nokta bulutlarında nokta başına sınıf veren küçük bir ağ. Girdi yalnız xyz koordinatları.

Depoda iki şey var:

- `model-PartNeXt.ipynb`: ilk notebook. [HF Space](https://huggingface.co/spaces/yusuf-tiryaki/PartNeXt) bu modeli kullanıyor. Aşağıdaki hatalar notebook'ta duruyor.
- `clifford_seg/`: notebook'tan çıkarılmış, hataları düzeltilmiş ve testlerle denetlenen paket. Sonuçlar bu paketle alındı.

## Makale

Y. Tiryaki, *A Lightweight Clifford-Algebra Graph Network for Semantic Segmentation of Forest Point Clouds*, Zenodo, 2026. DOI: [10.5281/zenodo.25505907](https://doi.org/10.5281/zenodo.25505907). PDF: [paper/paper.pdf](paper/paper.pdf), LaTeX kaynağı: [paper/](paper/).

Atıf:

```bibtex
@misc{tiryaki2026clifford,
  author    = {Tiryaki, Yusuf},
  title     = {A Lightweight Clifford-Algebra Graph Network for Semantic Segmentation of Forest Point Clouds},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25505907},
  url       = {https://doi.org/10.5281/zenodo.25505907}
}
```

## Sonuçlar

### FOR-instance: orman bulutlarında anlamsal bölütleme

Veri: [FOR-instance](https://zenodo.org/records/8287792) (yukarıdan LiDAR taramaları, 11 test parseli, 28,2 milyon nokta). Değerlendirme ForAINet'in protokolüne göre yapıldı: beş sınıf, yalnız xyz, 0,2 m voksel, her orijinal nokta en yakın voksel noktasının tahminini alır ve test parsellerindeki bütün noktalar ölçülür. Model ayrı doğrulama parsellerine göre seçildi; test parsellerinde bir kez ölçüldü.

| Sınıf (IoU, %) | V3 (bu depo) | ForAINet, yalnız xyz [1] |
| :--- | :---: | :---: |
| Alçak bitki örtüsü | 85,4 | 86,3 |
| Zemin | 72,6 | 73,7 |
| Gövde | **62,6** | 54,8 |
| Canlı dal | **94,0** | 93,5 |
| Ölü dal | **59,3** | 56,5 |
| **mIoU** | **74,8** | 73,0 |

- V3'te 2,1 milyon parametre var. ForAINet'in parametre sayısı yayınlanmadı.
- Model düşey eksen etrafındaki dönmeye karşı değişmez. Her silindiri rastgele bir açıyla döndürünce test mIoU'su 74,78 yerine 74,77 çıkıyor; fark sayısal.
- ForAINet ek nokta özellikleriyle %75,7'ye çıkıyor [1]. Bu depo yalnız xyz kullanıyor.
- Değerlendirmeyi makaledeki tarife göre biz kurduk; ForAINet'in kendi koduyla birebir karşılaştırma yapılmadı.
- Bu, ağaçları tek tek ayırma (örnek bölütleme) değil, yalnız nokta sınıflandırması.
- FOR-instance'ın ikinci sürümünde üç sınıfla ölçülen yeni modellerle (ForestFormer3D, SegmentAnyTreeV2) henüz karşılaştırılmadı.

### PartNeXt: nesnelerde parça bölütleme

Model: V2, yukarı eksen y, 667 bin parametre. Test kümesi veri kümesinin rastgele %20'si (4.632 nesne); bu yüzden PartNeXt makalesindeki sonuçlarla doğrudan karşılaştırılamaz.

| Değerlendirme | Nesne başına mIoU | Nokta doğruluğu | Parça örneği mIoU |
| :--- | :---: | :---: | :---: |
| Olduğu gibi | 36,8 | 55,6 | 36,0 |
| Yukarı eksen etrafında döndürülmüş | 36,8 | 55,6 | 36,0 |
| Rastgele döndürülmüş | 11,3 | 20,2 | 27,5 |

Bu README'nin önceki sürümünde yer alan "%32,04 mIoU ile P3-SAM ve SAMPart3D'yi geçiyor" iddiası geri çekildi:

- Sayı, aşağıdaki hataları taşıyan notebook'tan geliyor. Eğitim de 9. epoch'ta NaN ile çökmüştü.
- Notebook'ta etiketler kategori başına şablon numarasıydı. Farklı kategorilerin parçaları aynı sınıfa düşüyordu ve test nesnelerinin %35'i hiç etiket taşımıyordu.
- P3-SAM ve SAMPart3D başka bir görevi (eğitimsiz parça bulma) başka bir test listesinde ölçüyor.

## Düzeltilen hatalar

- **Clifford çarpımı:** Triton çekirdeğinde dört işaret yanlıştı (`e12·e123`, `e123·e1`, `e123·e2`, `e123·e3`). Çarpım birleşmeli değildi, dönmeye de eşdeğişken değildi. Geri yayılım da ileri hesabın türevini vermiyordu.
- **Komşuluk grafı:** `radius_graph`'ın komşu sınırı, sınırı aşan noktalarda komşuları arama sırasına göre seçiyordu; bulut döndürülünce graf değişiyordu. Artık yarıçap içindeki en yakın k komşu alınıyor.
- **Dikkat katmanı:** `[B, N, N, C, 8]` büyüklüğünde bir tensör kuruyordu. Artık kurmuyor.
- **Sınıf dışına girintilenmiş metot:** `resonance_gate` sınıfın dışında kalmıştı; notebook'taki kod olduğu gibi çalışmıyordu.

## Modeller

- **V1:** notebook mimarisi, hataları düzeltilmiş. Eşdeğişken değil.
- **V2:** baştan sona eşdeğişken. Doğrusal katmanlar dereceleri kendi içinde karıştırır, çıkış dönmeyle değişmeyen büyüklüklerden okunur. `up_axis` verilirse yalnız o eksen etrafında eşdeğişkendir.
- **V3** (dik sahneler için, `up_axis` gerekir):
  - Düşey eksen etrafındaki dönmenin bütün değişmezlerini okur: işaretli yükseklik ve düşey bileşenler. V2 yalnız derece normlarını okuyor.
  - Silindir içindeki yatay konumu görmez; yatay konum yalnız noktalar arası farklar olarak girer.
  - Her seviyede daha fazla katman ve geri dönüşte iyileştirme katmanları var.
  - Ağırlıkların hareketli ortalamasıyla eğitilir.

## Kurulum ve komutlar

Python 3.12, PyTorch, PyTorch Geometric ve torch_cluster gerekir. Triton isteğe bağlıdır; yoksa `--no-triton` ile saf PyTorch çarpımı kullanılır.

```bash
# Testler
python -m pytest -q tests/

# FOR-instance: veriyi hazırla, eğit, seçilen modeli test parsellerinde bir kez ölç
python -m clifford_seg.forest prepare --zip FORinstance_dataset.zip --out data/forinstance --download
python -m clifford_seg.train_forest --data data/forinstance --model v3 --ratio1 0.25 --ratio2 0.25 \
    --r2 1.5 --k2 24 --ema 0.998 --class-weights --schedule cosine --lr 1e-3 \
    --samples-per-epoch 1600 --epochs 14 --val-stride 4 --skip-test --out runs/forest-v3
python -m clifford_seg.train_forest --data data/forinstance --model v3 --ratio1 0.25 --ratio2 0.25 \
    --r2 1.5 --k2 24 --test-only --init runs/forest-v3/best.pt --out runs/forest-v3-test

# PartNeXt: önbelleği kur ve eğit
python -m clifford_seg.data materialize --out data_v2
python -m clifford_seg.train --model v2 --up-axis y --data-root data_v2 --out runs/v2
```

`kaggle/build.py`, paketi ve işleri tek bir Kaggle betiğine gömer. Yukarıdaki eğitimler bir T4 GPU'da koşuldu: V3 yaklaşık 9 saat sürdü ve 4,5 GB bellek kullandı.

## Kaynaklar

[1] B. Xiang ve ark., ForAINet. [arXiv:2312.15084](https://arxiv.org/abs/2312.15084), "basic" (yalnız xyz) ayarı.
