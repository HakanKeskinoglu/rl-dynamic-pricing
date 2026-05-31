# ROADMAP — rl-dynamic-pricing

Bu yol haritasının tek amacı var: **bu projeyi bitirmek.** Her fazın net bir
"bitti" tanımı (DoD) ve süre tahmini var. Fazları sırayla yap, atlama.

> Altın kural: Bir sonraki faza, mevcut fazın DoD'si yeşil olmadan geçme.

---

## Faz 0 — Temeller (1–2 saat) · ✅ TAMAMLANDI

PPO'ya geçmeden önce RL döngüsünü kendi elinle görmen lazım. Bunun için
FrozenLake + tabular Q-learning yaz (tek dosya, ayrı bir scratch klasöründe,
bu repo'ya girmesine gerek yok).

- `gymnasium`, `numpy`, `matplotlib` kur.
- `FrozenLake-v1`, `is_slippery=False`, Q-table'ı sıfırla, epsilon-greedy +
  epsilon decay, Bellman güncellemesi.
- Öğrenme eğrisini (100 episode ortalaması) çizdir.
- Sonra `is_slippery=True` yap ve neden bocaladığına bak (cevap: yüksek learning
  rate stokastik ortamda zıplatır → lr'yi düşür, episode'u artır).

**DoD:** Ajan deterministik FrozenLake'i çözüyor, öğrenme eğrisini gördün, ve
"Bellman güncellemesi ne yapıyor?" sorusunu kendi cümlelerinle cevaplayabiliyorsun.

> **Tamamlandı:** Deterministik `FrozenLake-v1` %100 başarı. Stokastik ortamda
> yüksek LR (0.9) %0, düşük LR (0.1) + daha fazla episode (20k) ile %70 başarı.
> Kod: `scratch/frozen_lake_qlearning.py`.

---

## Faz 1 — Ortam + Testler (yarım gün) · ✅ TAMAMLANDI

`envs/pricing_env.py` içine `DynamicPricingEnv`'i Gymnasium standardında yaz —
ama **önce testleri yaz, sonra geçecek kodu.** Bu sayede o çift gün-artışı bug'ı
en baştan imkânsız olur.

`tests/test_env.py` içine en az şunlar:
- `reset()` sonrası state vektörü beklenen başlangıç değerlerinde mi.
- N adım sonra `current_day == N` mi. ← çift artış bug'ını burası yakalar.
- Stok bitince `terminated == True` mi.
- Son güne gelince dönem-sonu cezası doğru hesaplanıyor mu.
- Observation her zaman `observation_space` sınırları içinde mi (`[0, 1]`).

**Kalibrasyon kontrolü (kritik):** En agresif indirimde, `total_days` boyunca
satılabilir maksimum adet `max_stock`'tan **büyük** olmalı. Aksi halde "stoğu
erit" hedefi matematiksel olarak çözülemez ve ajan ne yaparsa yapsın ceza yer.
Bunu da bir testle doğrula (örn. en yüksek talep rejiminde toplam beklenen satış
> max_stock).

**DoD:** `pytest` tamamen yeşil, kalibrasyon testi dahil.

> **Tamamlandı:** 23 testin tamamı geçiyor. Kalibrasyon: en düşük fiyatta 30 günlük
> beklenen talep ~255 > max_stock(50). En yüksek fiyatta ~49 < 75 (trivial değil).
> Kod: `envs/pricing_env.py`, testler: `tests/test_env.py`.

---

## Faz 2 — Baseline'lar (1–2 saat) · ✅ TAMAMLANDI

`baselines/strategies.py` içine üç naif strateji:
- **Sabit fiyat:** her gün taban fiyat (action 1).
- **Rastgele:** her gün rastgele fiyat.
- **Kural-tabanlı:** stok fazlaysa indir, azaldıkça zam.

Her birini aynı ortamda çok sayıda episode boyunca çalıştır, ortalama toplam kârı
ölç.

**DoD:** Elinde bir baseline kâr tablosu var. Bu senin "geçilmesi gereken
çıta"n. RL ajanını bundan önce eğitme — yoksa neyi geçtiğini bilemezsin.

> **Tamamlandı:** 1000 episode üzerinden baseline karşılaştırması:
> Fixed (ağır markup, 150TL) = 6802, Rule-based = 6372, Fixed (baz fiyat) = 4960,
> Random = 3977, Fixed (derin indirim) = 2487. Geçilmesi gereken çıta: **6802**.
> Kod: `baselines/strategies.py`, `baselines/run_baselines.py`.

---

## Faz 3 — PPO Eğitimi (yarım gün + eğitim süresi) · ✅ TAMAMLANDI

`train.py`: SB3 `PPO`, `MlpPolicy`, TensorBoard log, modeli `models/` altına
kaydet.

- Önce küçük `total_timesteps` ile "çalışıyor mu" testi yap, sonra artır.
- Reward ölçeği çok dengesizse (örn. dönem-sonu cezası günlük ödülü ezerse)
  ajan öğrenmez — reward bileşenlerini ölçekle. RL'in gerçek işi burası,
  sabır gerektirir.

**DoD:** Model eğitiliyor, kaydediliyor ve deterministik değerlendirmede en iyi
baseline'ı **geçiyor.** Geçmiyorsa: reward shaping / hiperparametre / state
tasarımına dön. (State'i `last_demand` yerine son 3 günün talebiyle
zenginleştirmek burada işe yarayabilir.)

> **Tamamlandı:** PPO (MlpPolicy, lr=3e-4) 300k adımda eğitildi. 100 ep'luk
> final değerlendirmede ortalama 7029 kâr → en iyi baseline'ı (6802) **+227**
> geçti. Model `models/ppo_pricing.zip`'e kaydedildi.
> Kod: `train.py`.

---

## Faz 4 — Değerlendirme + README + Ship (yarım gün) · ✅ TAMAMLANDI

- `evaluate.py`: RL ajanını baseline'larla **aynı grafikte** karşılaştır
  (kümülatif kâr). Fiyat kararları + stok tüketimi + kümülatif kâr panelleri.
- README'deki `Results` bölümünü **gerçek ölçtüğün** sayılarla doldur. Ölçmediğin
  sayıyı yazma.
- `Limitations` bölümünü olduğu gibi bırak — o dürüstlük senin lehine.
- GitHub'a push, `requirements.txt` tam, repo public.

**DoD:** Repo public; README'de baseline-vs-RL grafiği ve dürüst sınırlamalar
var; `pytest` yeşil.

> **Tamamlandı:** 500 episode değerlendirmede PPO (7007 TL) en iyi baseline'ı
> (6901 TL) %1.5 geçti, varyans %27 daha düşük. `portfolio_performance_chart.png`
> oluşturuldu. README sonuçlarla güncellendi. 23 test yeşil.
> Kod: `evaluate.py`.

---

## v1'e GİRMEYECEK (scope kilidi)

Bunlar iyi fikirler ama v1'i şişirip yarım bırakma tuzakları. Bitirene kadar
dokunma; aşağıda park etsinler:

- Continuous action space + SAC / TD3
- Çoklu ürün / rakip fiyatı / ikame etkileri
- `config.yaml` + hiperparametre sweep
- Web arayüzü / canlı demo
- Talep modelini üssel/log-lineer yapmak (mevcut doğrusal hâli v1 için yeterli)

**v2 fikirleri park yeri:** yukarıdakileri buraya not al, v1 yayınlanınca aç.

---

## Toplam tahmini süre

~2.5–3 gün net çalışma. Faz 0'ı bugün bir saatte bitir, gerisi parça parça.
Önemli olan hız değil — her fazın DoD'sini gerçekten yeşil yapıp bir sonrakine
geçmek.