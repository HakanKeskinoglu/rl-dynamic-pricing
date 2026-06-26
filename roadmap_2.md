# ROADMAP v2 — rl-dynamic-pricing

**Amaç:** Ortamı durağanlıktan çıkarıp adaptasyon gerektirir hale getirmek, böylece
RL ajanı en iyi *sabit* fiyatı gürültünün ötesinde net olarak geçsin. v1'in zayıf
sonucunu (RL ≈ sabit, %1.5) güçlü bir sonuca ve dürüst bir hikâyeye çevirmek.

> **v2 başarı tanımı:** PPO, yeni ortamda en iyi sabit fiyatı standart hatanın
> birkaç katı kadar net geçmeli; ideal olarak elle yazılmış kural-tabanlı adaptif
> sezgisele de eşit/üstün gelmeli. Bu sağlanmadan LinkedIn'deki sayıyı doldurma.

İki **sessiz katil** var; ikisi de testle yakalanır, aşağıda işaretli:
- 🔪 `reset()`'te `base_demand` değişince `_expected_demands`'i yeniden hesaplamamak. **(Faz 2'de fix edildi)**
- 🔪 `last_demand`'i rejime-göreli normalize edip rejimi ajandan gizlemek. **(Faz 2'de fix edildi)**

---

## Faz 1 — Yeni testler (RED) · yarım gün ✅

Önce testleri yaz; env'i değiştirmeden çalıştır, **kırmızı** olmalılar. TDD'nin amacı bu.

- `reset()` farklı seed'lerde farklı `base_demand` veriyor; aynı seed'de aynısını üretiyor.
- Rejim episode **içinde** sabit (step boyunca `base_demand` değişmiyor).
- 🔪 `reset()` sonrası `_expected_demands` gerçekten güncelleniyor (eski değerle kalmıyor).
- 🔪 Sabit ölçek iki yönlü test: **aynı** absolut `last_demand` → **aynı** normalize değer (rejime-göreli değil); **farklı** absolut `last_demand` → **farklı** normalize değer (sinyal absolut seviyeyi taşıyor, rejim buradan çıkarılabilir).
- Çift-uç kalibrasyon: en düşük rejimde en düşük fiyatla stok eritilebiliyor; en yüksek rejimde yüksek fiyat problemi triviale çevirmiyor.
- `check_env(env)` (SB3) uyumluluk testi: Gymnasium/SB3 API sözleşmesini doğrular.

**DoD:** Yeni testler yazılı ve (env değişmeden) kırmızı. ✅

> **Tamamlandı.** `tests/test_env.py`'ye 13 yeni test eklendi (6 yeni sınıf).
> Kırmızı durum doğrulandı: `demand_low`/`demand_high` env'de olmadığı için 11
> ERROR + 2 FAILED; mevcut 23 v1 testi bozulmadı. Toplam 36 test.

---

## Faz 2 — Env değişiklikleri (GREEN) · yarım gün ✅

- `__init__`'e `demand_low`, `demand_high` parametreleri eklendi. Randomized mod
  sadece ikisi birden verildiğinde aktif; sadece `base_demand=` verilirse v1
  backward-compat davranışı korunur.
- `reset()`'in ilk satırı `super().reset(seed=seed)` → `self.np_random` seed'leniyor.
- `reset()`'te `self.base_demand = float(self.np_random.uniform(demand_low, demand_high))`
  ve **hemen ardından** `_recompute_expected_demands()` (helper'a taşındı;
  `_prices` `base_demand`'e bağlı değil, `__init__`'te kaldı). `step()` artık
  `self.np_random.poisson(...)` kullanıyor. 🔪 #1 fix
- `_obs()`'te `last_demand` normalizasyonu **sabit** ölçeğe çekildi:
  randomized modda `demand_high × (base_price/düşük_fiyat)^elasticity`,
  `__init__`'te bir kez hesaplanır. Absolut talep görünür. 🔪 #2 fix
- Gerilimi doğrula: düşük rejimde yüksek fiyat stok bırakıyor (ceza), yüksek
  rejimde yüksek fiyat stoğu erior (marj). Optimal fiyat rejime göre değişmeli.

**DoD:** Faz 1'in tüm testleri yeşil; gerilim sayılarla doğrulandı. ✅

> **Tamamlandı.** 36/36 test PASSED (23 v1 + 13 v2). Gerilim 200-seed ortalama
> kâr tablosuyla doğrulandı — optimal sabit fiyat rejime göre değişiyor:
>
> | rejim | 50 | 75 | 100 | 125 | 150 | en iyi |
> |---|---|---|---|---|---|---|
> | 2.0 | 2480 | 3711 | 4907 | 5087 | 4469 | 125 |
> | 3.0 | 2487 | 3725 | 4960 | 6191 | 6887 | 150 |
> | 4.0 | 2491 | 3732 | 4970 | 6208 | 7442 | 150 |
>
> Düşük rejim×yüksek fiyat stok bırakıyor (ceza); yüksek rejim×yüksek fiyat stoğu
> eritiyor (marj) → adaptasyon zorunlu.
>
> **Not:** `demand_high=6.0` olsaydı yüksek rejim×yüksek fiyat testi triviale
> düşerdi (toplam talep > 1.5×max_stock). `DEFAULT_ENV_CONFIG` için `4.0` seçildi;
> kalibrasyon gerilimini koruyan maksimum değer.

---

## Faz 3 — Baseline'ları yeniden ayarla · 1–2 saat ✅

v1'in "en iyi sabiti" bu ortamda artık geçerli değil — yeniden bul.

- Yeni ortamda tüm sabit fiyatları grid-search'le, beklenen kârı en yüksek olanı
  "en iyi sabit" olarak belirle (adapte olmayan çıta).
- Kural-tabanlı adaptif sezgiseli koru/güçlendir: "geride kalınca indir, öndeysen tut".

**DoD:** Yeni ortamda baseline kâr tablosu hazır (en iyi sabit + kural-tabanlı). ✅

> **Tamamlandı.** `baselines/run_baselines.py` her fiyat seviyesi için ayrı
> sabit-strateji çalıştırır (grid-search) ve "en iyi sabiti" yeni ortamda dürüst
> belirler. `baselines/strategies.py`'ye **Poisson-bilgili** yeni bir adaptif
> sezgisel (`adaptive_rule_based`) eklendi: rejimi `(action, demand)` geçmişinden
> tahmin eder ve her aday fiyat için kalan ufukta Poisson beklenen değerini
> kullanarak `E[min(Poisson(λ), stock)]` kârını projeksiyonlar (satış-out upside'ını
> yakalar). `scipy` `requirements.txt`'ye eklendi.
>
> 1000-seed baseline tablosu:
>
> | Strateji | Ortalama Kâr | Std | Medyan |
> |---|---|---|---|
> | Fixed (50 TL) | 2,487 | 4 | 2,488 |
> | Fixed (75 TL) | 3,724 | 7 | 3,725 |
> | Fixed (100 TL) | 4,957 | 30 | 4,961 |
> | Fixed (125 TL) | 6,052 | 422 | 6,194 |
> | **Fixed (150 TL)** ← en iyi sabit | **6,582** | 1,128 | 7,258 |
> | Random | 3,972 | 517 | 3,949 |
> | Rule-based (oracle) | 6,278 | 458 | 6,393 |
> | **Rule-based (adaptive)** ← en iyi toplam | **6,605** | 739 | 6,762 |
>
> **En iyi sabit (adapte olmayan çıta) = 6,582 TL** (Fixed 150 TL).
> Rule-based (adaptive) +23 TL ≈ +0.3% ⇒ PPO'nun geçmesi gereken çıta **net**
> sabit sürümüdür; kural-tabanlı sağlam bir adaptif çıta. Düşük rejimde adaptif
> +250 TL avantaj; yüksek rejimde sabit-elektronik muadili (uyum avantajı küçük
> çünkü yüksek rejimde "her zaman 150 TL" de zaten optimal).

---

## Faz 4 — PPO yeniden eğit + dürüst ölç · yarım gün + eğitim ✅

- Randomize ortamda PPO eğit (vec env, TensorBoard).
- **Paired** karşılaştırma — üç politikayı da **aynı episode seed setinde** (aynı
  rejim çekilişlerinde) çalıştır: en iyi sabit · kural-tabanlı · PPO. Sonra episode
  başına fark al: `diff_i = PPO_i − en_iyi_sabit_i`. Bunu unpaired ortalama
  karşılaştırmasına tercih et; çünkü episode'lar arası varyansın çoğu rejim
  çekilişinden gelir ve paired farkta o varyans iptal olur → `SE(diff)` küçülür.
- Başarı kriteri: `mean(diff) > 2·SE(diff)` (güçlüsü için `> 3·SE(diff)`),
  `SE(diff) = std(diff) / sqrt(n)`.
- PPO sabiti geçmiyorsa RL'in işi burada: state'i zenginleştir (örn. son 3 günün
  talebi), reward ölçeğini düzelt, ya da rejim aralığını genişlet.

**DoD:** `mean(diff) > 2·SE(diff)` sağlanıyor (yani PPO sabiti istatistiksel olarak
net geçiyor), tercihen kural-tabanlıya da eşit/üstün. Gerçek yüzde elde. ✅

> **Tamamlandı.** PPO 500k adım eğitildi (`VecNormalize`, `EvalCallback`,
> `StopTrainingOnNoModelImprovement` ile 500k'da early-stop). Eğitim
> `explained_variance=0.963` → değer fonksiyonu kârı iyi açıklıyor.
>
> `eval_final.py` paired karşılaştırma script'ine dönüştürüldü — 500 episode'ı
> her politika için **aynı 1000–1499 seed setinde** (≡ aynı rejim çekilişleri)
> çalıştırır, episode başına paired diff ve `SE(diff)` üretir.
>
> **Paired sonuçlar (500 episode):**
>
> | Politika | Ort. Kâr | Std |
> |---|---|---|
> | **PPO (RL)** | **6,670** | 794 |
> | Best fixed (150 TL) | 6,426 | 1,224 |
> | Rule-based (oracle) | 6,238 | 483 |
> | Rule-based (adaptive) | 6,500 | 745 |
>
> **Paired farklar (regime varyansı iptal):**
>
> | Karşılaştırma | mean(diff) | SE(diff) | t | verdict |
> |---|---|---|---|---|
> | PPO − En iyi sabit (150 TL) | **+245** | 27 | **9.08** | **STRONG (>3·SE)** |
> | PPO − Rule-based (oracle) | +433 | 19 | 23.0 | STRONG |
> | PPO − Rule-based (adaptive) | +171 | 18 | 9.30 | STRONG |
>
> Başarı kriteri `mean(diff) > 2·SE(diff)` **3× aşıldı** (>3·SE her üç
> karşılaştırmada). PPO en iyi sabiti net geçiyor **ve** güçlü adaptif sezgiseli
> de geçiyor.
>
> **Gerçek yüzde:** PPO, en iyi sabiti paired karşılaştırmada **%3.8** üstte
> (`245 / 6426`); yüksek rejim varyansı nedeniyle unpaired tablo farkı küçük
> görünse de paired'da rejim gürültüsü iptal olunca fark nettir. v1'in %1.5'ından
> belirgin iyileşme.

---

## Faz 5 — Repo + README + post · yarım gün ✅

- README `Results`: v1 vs v2 karşılaştırması + "v1 durağandı, sabit optimaldi;
  talebi rastgeleleştirince adaptasyon zorunlu oldu, RL net fark attı" hikâyesi.
- Temizlik: `evaluate.py` ve `eval_final.py`'yi tek kanonik script'te birleştir;
  `LICENSE` dosyası ekle (README "MIT" diyor); `models/*.zip` binary'lerini
  `.gitignore`'a uygun şekilde repo'dan çıkar.
- Commit + push.
- LinkedIn B postundaki `%[ölçtüğün sayı]`'yı **Faz 4'te ölçtüğün** gerçek değerle doldur.

**DoD:** Repo güncel, README iki versiyonun da sonucunu içeriyor, post gerçek
sayıyla hazır. ✅

> **Tamamlandı.**
> - `eval_final.py` silindi; `evaluate.py` artık tek kanonik script — paired
>   500-episode ölçümü (default) **ve** tek-episode trajectory chart (`--chart`).
> - `LICENSE` (MIT) eklendi.
> - `.gitignore`'a `models/*.zip`, `models/*.pkl` eklendi; takipten çıkarıldılar
>   (yerelde duruyor, repodan gittiler — `train.py` ile yeniden üretilebilir).
> - README "v1 → v2 story" — durağan ortamda sabit fiyatın optimal olması →
>   rastgele rejimde adaptasyon zorunlu → RL'in net geçmesi hikâyesi + iki sessiz
>   katilin düzeltildiği notu; v1 ve v2 sonuç tabloları yan yana; paired diff
>   tablosu ve t-istatistiği.
> - LinkedIn postundaki değer: **%3.8** (paired, PPO'nun en iyi sabit üstünlüğü).

---

## v2'ye GİRMEYECEK (scope kilidi)

- Continuous action space + SAC / TD3
- Çoklu ürün / rakip fiyatı / ikame
- `config.yaml` + hiperparametre sweep
- Web arayüzü / canlı demo

(Opsiyonel, düşük öncelik: gün limitinde `terminated` yerine `truncated` kullanmak —
doğru bootstrap için daha temiz, keskin bir mülakatçı sorabilir.)

---

## Toplam tahmini süre

~2–2.5 gün net çalışma. Kritik olan hız değil; Faz 4'te PPO'nun sabiti **gerçekten**
geçtiğini görmek. O an gelene kadar postu atma.