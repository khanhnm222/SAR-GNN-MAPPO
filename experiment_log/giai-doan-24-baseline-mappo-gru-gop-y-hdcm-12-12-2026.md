[← Giai đoạn 23](giai-doan-23-ablation-ham-thuong-medium-gcn-26-09-2026.md) · [↑ Mục lục](../EXPERIMENT_LOG.md)

# Giai đoạn 24 — Baseline MAPPO-GRU (không đồ thị, có bộ nhớ) theo góp ý HĐCM (11–12/12/2026)

### Lý do

HĐCM (11/12/2026) yêu cầu một baseline MAPPO + GRU không dùng đồ thị, để tách đóng góp của bộ nhớ thời gian khỏi đóng góp
của truyền tin qua đồ thị (RQ2). Trước giai đoạn này, so sánh duy nhất về GRU là MAPPO-DGAT với MAPPO-GAT, tức là bộ nhớ
luôn đi kèm đồ thị.

### Cấu hình

- Mã: `MLPGRUEncoder` trong `models/encoders.py` (MLP 3 lớp như MAPPO-MLP, thêm `GRUCell(64)`; `needs_graph = False`,
  `use_gru = True`, 36.544 tham số encoder); `train.py` ánh xạ `mappo_gru → mlp_gru`; trainer dùng BPTT 8 bước như DGAT.
  Hai kiểm thử mới trong `scripts/selftest_review_fixes.py`.
- Lệnh: `python -m scripts.run_mappo_gru --max-jobs 6`: 30 lượt (3 kịch bản × seed 0–9; 500k / 800k / 1M bước), cùng
  bản đồ test với `results`, rồi zero-shot fixed-map và density (seed 0–9, 10 episode) và ghi lại
  `architecture_ablation.json`.
- Kiểm định bộ nhớ đặt trong `memory_pairs` (MAPPO-GRU vs MAPPO-MLP; MAPPO-DGAT vs MAPPO-GAT), **không** đưa vào họ so
  sánh của `ARCHITECTURE_ABLATION_ORDER` hay `proposed_vs_baselines` trên web, nên mọi p-value và hiệu chỉnh Bonferroni
  của các giai đoạn trước giữ nguyên (đã đối chiếu: dữ liệu web cũ trùng khớp, chỉ thêm mục MAPPO-GRU).
- Thời gian: 24,3 giờ (11/12 22:59 → 12/12 23:19), không lượt nào lỗi; máy ngủ 00:08–07:09 làm 4 lượt Easy dừng ~7 giờ.
- Lưu ý: 10 seed của MAPPO-GRU chạy trong cùng một đợt; cách chia "đợt A / đợt B" trong bảng tự động dưới đây chỉ là chia
  theo seed (0–4 / 5–9), không phải hai đợt chạy độc lập như các phương pháp khác.

### Kết luận

- Trên kịch bản huấn luyện, MAPPO-GRU ngang MAPPO-MLP ở cả ba kịch bản (VDR: Easy 0,872 / 0,874, p = 0,86; Medium
  0,634 / 0,659, p = 0,46; Hard 0,349 / 0,362, p = 0,58). Riêng Coverage ở Medium thấp hơn (0,622 / 0,656, p = 0,011).
- Zero-shot: MAPPO-GRU không tổng quát hoá tốt hơn MAPPO-MLP ở mức N nào; trên Hard, MAPPO-GCN cao hơn MAPPO-GRU ở mọi N của
  cả hai chế độ (Welch, chưa hiệu chỉnh nhiều so sánh).
- Như vậy, phần lợi thế khi tổng quát hoá đến từ truyền tin qua đồ thị chứ không từ bộ nhớ. Một giải thích hợp lý (chưa
  kiểm chứng): bản đồ niềm tin hợp nhất đã mang thông tin lịch sử nên GRU không thêm được gì.
- Hình 5.4, 5.7, 5.8 (`scripts/make_chapter5_figures.py`), dữ liệu web (`scripts/export_web_data.py`, thẻ "Bộ nhớ không đồ
  thị" ở trang So sánh) và `scripts/stage_report.py` đã có MAPPO-GRU.

<!-- AUTO:rep-easy -->
### Kết quả tự động — easy (cập nhật 12/12/2026 23:36)

Trạng thái dữ liệu: đợt A = seed 0–4, đợt B = seed 5–9; đợt B đã có Random Walk 5/5, Greedy 5/5, MADDPG 5/5, MAPPO-MLP 5/5, MAPPO-GRU 5/5, MAPPO-GCN 5/5, MAPPO-GAT 5/5, MAPPO-DGAT 5/5 — **đầy đủ**.

**VDR theo đợt** (mean ± sd liên-seed; p = Welch đợt A vs B):

| Phương pháp | Đợt A | Đợt B | Δ (B−A) | p | Gộp |
|---|---|---|---|---|---|
| Random Walk | 0,410 ± 0,078 | 0,382 ± 0,019 (n=5) | -0,028 | 0,47 | 0,396 ± 0,056 (n=10) |
| Greedy | 0,678 ± 0,031 | 0,656 ± 0,065 (n=5) | -0,022 | 0,52 | 0,667 ± 0,049 (n=10) |
| MADDPG | 0,149 ± 0,016 | 0,101 ± 0,029 (n=5) | -0,048 | 0,02 | 0,125 ± 0,033 (n=10) |
| MAPPO-MLP | 0,881 ± 0,038 | 0,868 ± 0,028 (n=5) | -0,013 | 0,55 | 0,874 ± 0,032 (n=10) |
| MAPPO-GRU | 0,879 ± 0,019 | 0,865 ± 0,013 (n=5) | -0,014 | 0,23 | 0,872 ± 0,017 (n=10) |
| MAPPO-GCN | 0,930 ± 0,030 | 0,911 ± 0,019 (n=5) | -0,019 | 0,27 | 0,921 ± 0,026 (n=10) |
| MAPPO-GAT | 0,916 ± 0,027 | 0,878 ± 0,016 (n=5) | -0,039 | 0,03 | 0,897 ± 0,029 (n=10) |
| MAPPO-DGAT | 0,884 ± 0,032 | 0,857 ± 0,020 (n=5) | -0,027 | 0,15 | 0,870 ± 0,029 (n=10) |

**Coverage theo đợt** (mean ± sd liên-seed; p = Welch đợt A vs B):

| Phương pháp | Đợt A | Đợt B | Δ (B−A) | p | Gộp |
|---|---|---|---|---|---|
| Random Walk | 0,395 ± 0,006 | 0,394 ± 0,011 (n=5) | -0,001 | 0,87 | 0,394 ± 0,008 (n=10) |
| Greedy | 0,608 ± 0,027 | 0,625 ± 0,029 (n=5) | +0,017 | 0,35 | 0,617 ± 0,028 (n=10) |
| MADDPG | 0,121 ± 0,000 | 0,121 ± 0,000 (n=5) | +0,000 | 0,36 | 0,121 ± 0,000 (n=10) |
| MAPPO-MLP | 0,747 ± 0,027 | 0,785 ± 0,024 (n=5) | +0,038 | 0,05 | 0,766 ± 0,032 (n=10) |
| MAPPO-GRU | 0,752 ± 0,023 | 0,766 ± 0,030 (n=5) | +0,014 | 0,43 | 0,759 ± 0,027 (n=10) |
| MAPPO-GCN | 0,757 ± 0,021 | 0,804 ± 0,019 (n=5) | +0,047 | 0,01 | 0,781 ± 0,031 (n=10) |
| MAPPO-GAT | 0,751 ± 0,014 | 0,790 ± 0,019 (n=5) | +0,039 | 0,01 | 0,770 ± 0,026 (n=10) |
| MAPPO-DGAT | 0,731 ± 0,026 | 0,782 ± 0,034 (n=5) | +0,051 | 0,03 | 0,757 ± 0,039 (n=10) |

**Kiểm định gộp** (Welch t / Mann–Whitney / Cohen's d; theo cặp seed = cùng bộ bản đồ test; α' Bonferroni = 0,0167 cho 3 so sánh với MLP):

| Chỉ số | So sánh | n | Δ | p Welch | p MW | d | Theo cặp: thắng / p | Bonferroni |
|---|---|---|---|---|---|---|---|---|
| VDR | MAPPO-GCN vs MAPPO-MLP | 10/10 | +0,047 | 0,0024 | 0,0036 | +1,59 | 9/10 / 0,0017 | đạt |
| VDR | MAPPO-GAT vs MAPPO-MLP | 10/10 | +0,023 | 0,1132 | 0,1041 | +0,74 | 6/10 / 0,0705 | không |
| VDR | MAPPO-DGAT vs MAPPO-MLP | 10/10 | -0,004 | 0,7860 | 0,8205 | -0,12 | 4/10 / 0,7654 | không |
| VDR | MAPPO-DGAT vs MAPPO-GAT | 10/10 | -0,027 | 0,0554 | 0,0539 | -0,92 | 2/10 / 0,0401 | không |
| VDR | MAPPO-GAT vs MAPPO-GCN | 10/10 | -0,024 | 0,0711 | 0,0757 | -0,86 | 3/10 / 0,1045 | không |
| VDR | MAPPO-DGAT vs MAPPO-GCN | 10/10 | -0,050 | 0,0007 | 0,0036 | -1,82 | 2/10 / 0,0012 | đạt |
| VDR | MAPPO-GCN vs Greedy | 10/10 | +0,254 | 0,0000 | 0,0002 | +6,43 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-GAT vs Greedy | 10/10 | +0,230 | 0,0000 | 0,0002 | +5,69 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-MLP vs Greedy | 10/10 | +0,207 | 0,0000 | 0,0002 | +4,98 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-DGAT vs Greedy | 10/10 | +0,203 | 0,0000 | 0,0002 | +5,03 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-GRU vs MAPPO-MLP | 10/10 | -0,002 | 0,8613 | 1,0000 | -0,08 | 6/10 / 0,7932 | không |
| VDR | MAPPO-GCN vs MAPPO-GRU | 10/10 | +0,049 | 0,0002 | 0,0005 | +2,19 | 9/10 / 0,0001 | đạt |
| VDR | MAPPO-GAT vs MAPPO-GRU | 10/10 | +0,025 | 0,0347 | 0,0639 | +1,04 | 8/10 / 0,0329 | * |
| VDR | MAPPO-DGAT vs MAPPO-GRU | 10/10 | -0,002 | 0,8742 | 0,6230 | -0,07 | 5/10 / 0,8194 | không |
| Coverage | MAPPO-GCN vs MAPPO-MLP | 10/10 | +0,014 | 0,3251 | 0,3847 | +0,45 | 7/10 / 0,1037 | không |
| Coverage | MAPPO-GAT vs MAPPO-MLP | 10/10 | +0,004 | 0,7592 | 0,9698 | +0,14 | 4/10 / 0,6488 | không |
| Coverage | MAPPO-DGAT vs MAPPO-MLP | 10/10 | -0,010 | 0,5521 | 0,6232 | -0,27 | 4/10 / 0,5320 | không |
| Coverage | MAPPO-DGAT vs MAPPO-GAT | 10/10 | -0,014 | 0,3710 | 0,3847 | -0,41 | 5/10 / 0,2600 | không |
| Coverage | MAPPO-GAT vs MAPPO-GCN | 10/10 | -0,010 | 0,4373 | 0,5708 | -0,36 | 4/10 / 0,1841 | không |
| Coverage | MAPPO-DGAT vs MAPPO-GCN | 10/10 | -0,024 | 0,1503 | 0,1620 | -0,67 | 4/10 / 0,0715 | không |
| Coverage | MAPPO-GCN vs Greedy | 10/10 | +0,164 | 0,0000 | 0,0002 | +5,58 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-GAT vs Greedy | 10/10 | +0,154 | 0,0000 | 0,0002 | +5,76 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-MLP vs Greedy | 10/10 | +0,150 | 0,0000 | 0,0002 | +5,06 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-DGAT vs Greedy | 10/10 | +0,140 | 0,0000 | 0,0002 | +4,14 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-GRU vs MAPPO-MLP | 10/10 | -0,007 | 0,5826 | 0,6232 | -0,25 | 5/10 / 0,4510 | không |
| Coverage | MAPPO-GCN vs MAPPO-GRU | 10/10 | +0,021 | 0,1149 | 0,0890 | +0,74 | 9/10 / 0,0207 | không |
| Coverage | MAPPO-GAT vs MAPPO-GRU | 10/10 | +0,011 | 0,3470 | 0,3447 | +0,43 | 6/10 / 0,3212 | không |
| Coverage | MAPPO-DGAT vs MAPPO-GRU | 10/10 | -0,002 | 0,8781 | 0,9097 | -0,07 | 6/10 / 0,8576 | không |

Độ khó khối bản đồ test theo seed (VDR trung bình 5 phương pháp không ngẫu nhiên): seed 0: 0,841, seed 1: 0,887, seed 2: 0,858, seed 3: 0,855, seed 4: 0,849, seed 5: 0,832, seed 6: 0,846, seed 7: 0,816, seed 8: 0,842, seed 9: 0,834

![Hai đợt seed và gộp — easy](assets/giai-doan-24/easy/fig_batches_easy.png)

![Giá trị từng seed — easy](assets/giai-doan-24/easy/fig_perseed_easy.png)

![Learning curve — easy](assets/giai-doan-24/easy/fig_curves_easy.png)

Dữ liệu thô: `assets/giai-doan-24/easy/per_seed_easy.csv`, `summary_easy_*.csv`, `tests_easy.csv`.
<!-- /AUTO:rep-easy -->

<!-- AUTO:rep-medium -->
### Kết quả tự động — medium (cập nhật 12/12/2026 23:37)

Trạng thái dữ liệu: đợt A = seed 0–4, đợt B = seed 5–9; đợt B đã có Random Walk 5/5, Greedy 5/5, MADDPG 5/5, MAPPO-MLP 5/5, MAPPO-GRU 5/5, MAPPO-GCN 5/5, MAPPO-GAT 5/5, MAPPO-DGAT 5/5 — **đầy đủ**.

**VDR theo đợt** (mean ± sd liên-seed; p = Welch đợt A vs B):

| Phương pháp | Đợt A | Đợt B | Δ (B−A) | p | Gộp |
|---|---|---|---|---|---|
| Random Walk | 0,183 ± 0,018 | 0,131 ± 0,032 (n=5) | -0,051 | 0,02 | 0,157 ± 0,037 (n=10) |
| Greedy | 0,498 ± 0,042 | 0,485 ± 0,031 (n=5) | -0,012 | 0,61 | 0,492 ± 0,035 (n=10) |
| MADDPG | 0,209 ± 0,117 | 0,192 ± 0,087 (n=5) | -0,017 | 0,80 | 0,200 ± 0,098 (n=10) |
| MAPPO-MLP | 0,705 ± 0,041 | 0,612 ± 0,046 (n=5) | -0,094 | 0,01 | 0,659 ± 0,064 (n=10) |
| MAPPO-GRU | 0,639 ± 0,094 | 0,629 ± 0,067 (n=5) | -0,010 | 0,85 | 0,634 ± 0,077 (n=10) |
| MAPPO-GCN | 0,717 ± 0,030 | 0,687 ± 0,046 (n=5) | -0,030 | 0,27 | 0,702 ± 0,040 (n=10) |
| MAPPO-GAT | 0,676 ± 0,052 | 0,668 ± 0,040 (n=5) | -0,008 | 0,79 | 0,672 ± 0,044 (n=10) |
| MAPPO-DGAT | 0,644 ± 0,053 | 0,633 ± 0,062 (n=5) | -0,010 | 0,78 | 0,638 ± 0,055 (n=10) |

**Coverage theo đợt** (mean ± sd liên-seed; p = Welch đợt A vs B):

| Phương pháp | Đợt A | Đợt B | Δ (B−A) | p | Gộp |
|---|---|---|---|---|---|
| Random Walk | 0,149 ± 0,002 | 0,150 ± 0,005 (n=5) | +0,001 | 0,72 | 0,150 ± 0,004 (n=10) |
| Greedy | 0,516 ± 0,010 | 0,514 ± 0,011 (n=5) | -0,002 | 0,77 | 0,515 ± 0,010 (n=10) |
| MADDPG | 0,206 ± 0,119 | 0,217 ± 0,070 (n=5) | +0,011 | 0,86 | 0,212 ± 0,092 (n=10) |
| MAPPO-MLP | 0,661 ± 0,021 | 0,652 ± 0,010 (n=5) | -0,009 | 0,42 | 0,656 ± 0,016 (n=10) |
| MAPPO-GRU | 0,617 ± 0,064 | 0,628 ± 0,014 (n=5) | +0,011 | 0,73 | 0,622 ± 0,044 (n=10) |
| MAPPO-GCN | 0,677 ± 0,019 | 0,675 ± 0,014 (n=5) | -0,002 | 0,85 | 0,676 ± 0,015 (n=10) |
| MAPPO-GAT | 0,638 ± 0,019 | 0,666 ± 0,021 (n=5) | +0,028 | 0,06 | 0,652 ± 0,024 (n=10) |
| MAPPO-DGAT | 0,636 ± 0,018 | 0,636 ± 0,021 (n=5) | +0,000 | 1,00 | 0,636 ± 0,019 (n=10) |

**Kiểm định gộp** (Welch t / Mann–Whitney / Cohen's d; theo cặp seed = cùng bộ bản đồ test; α' Bonferroni = 0,0167 cho 3 so sánh với MLP):

| Chỉ số | So sánh | n | Δ | p Welch | p MW | d | Theo cặp: thắng / p | Bonferroni |
|---|---|---|---|---|---|---|---|---|
| VDR | MAPPO-GCN vs MAPPO-MLP | 10/10 | +0,043 | 0,0888 | 0,1620 | +0,81 | 8/10 / 0,0178 | không |
| VDR | MAPPO-GAT vs MAPPO-MLP | 10/10 | +0,014 | 0,5914 | 0,5708 | +0,25 | 4/10 / 0,5337 | không |
| VDR | MAPPO-DGAT vs MAPPO-MLP | 10/10 | -0,020 | 0,4603 | 0,4274 | -0,34 | 4/10 / 0,4209 | không |
| VDR | MAPPO-DGAT vs MAPPO-GAT | 10/10 | -0,034 | 0,1487 | 0,1620 | -0,68 | 3/10 / 0,0725 | không |
| VDR | MAPPO-GAT vs MAPPO-GCN | 10/10 | -0,030 | 0,1288 | 0,1620 | -0,71 | 2/10 / 0,0915 | không |
| VDR | MAPPO-DGAT vs MAPPO-GCN | 10/10 | -0,064 | 0,0088 | 0,0140 | -1,33 | 1/10 / 0,0010 | đạt |
| VDR | MAPPO-GCN vs Greedy | 10/10 | +0,210 | 0,0000 | 0,0002 | +5,60 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-GAT vs Greedy | 10/10 | +0,180 | 0,0000 | 0,0002 | +4,52 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-MLP vs Greedy | 10/10 | +0,167 | 0,0000 | 0,0002 | +3,22 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-DGAT vs Greedy | 10/10 | +0,147 | 0,0000 | 0,0002 | +3,19 | 10/10 / 0,0000 | đạt |
| VDR | MAPPO-GRU vs MAPPO-MLP | 10/10 | -0,024 | 0,4566 | 0,5708 | -0,34 | 4/10 / 0,2830 | không |
| VDR | MAPPO-GCN vs MAPPO-GRU | 10/10 | +0,068 | 0,0278 | 0,0312 | +1,10 | 9/10 / 0,0170 | * |
| VDR | MAPPO-GAT vs MAPPO-GRU | 10/10 | +0,038 | 0,2010 | 0,2730 | +0,60 | 7/10 / 0,1260 | không |
| VDR | MAPPO-DGAT vs MAPPO-GRU | 10/10 | +0,004 | 0,8952 | 0,8501 | +0,06 | 4/10 / 0,8823 | không |
| Coverage | MAPPO-GCN vs MAPPO-MLP | 10/10 | +0,020 | 0,0116 | 0,0140 | +1,26 | 9/10 / 0,0272 | đạt |
| Coverage | MAPPO-GAT vs MAPPO-MLP | 10/10 | -0,004 | 0,6634 | 0,7337 | -0,20 | 5/10 / 0,7175 | không |
| Coverage | MAPPO-DGAT vs MAPPO-MLP | 10/10 | -0,020 | 0,0194 | 0,0211 | -1,15 | 2/10 / 0,0407 | * |
| Coverage | MAPPO-DGAT vs MAPPO-GAT | 10/10 | -0,016 | 0,1183 | 0,1212 | -0,74 | 3/10 / 0,0631 | không |
| Coverage | MAPPO-GAT vs MAPPO-GCN | 10/10 | -0,024 | 0,0188 | 0,0211 | -1,18 | 2/10 / 0,0224 | * |
| Coverage | MAPPO-DGAT vs MAPPO-GCN | 10/10 | -0,040 | 0,0001 | 0,0008 | -2,33 | 0/10 / 0,0002 | đạt |
| Coverage | MAPPO-GCN vs Greedy | 10/10 | +0,161 | 0,0000 | 0,0002 | +12,53 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-GAT vs Greedy | 10/10 | +0,138 | 0,0000 | 0,0002 | +7,47 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-MLP vs Greedy | 10/10 | +0,142 | 0,0000 | 0,0002 | +10,69 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-DGAT vs Greedy | 10/10 | +0,122 | 0,0000 | 0,0002 | +8,22 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-GRU vs MAPPO-MLP | 10/10 | -0,034 | 0,0422 | 0,0113 | -1,02 | 2/10 / 0,0938 | * |
| Coverage | MAPPO-GCN vs MAPPO-GRU | 10/10 | +0,054 | 0,0039 | 0,0004 | +1,62 | 10/10 / 0,0027 | đạt |
| Coverage | MAPPO-GAT vs MAPPO-GRU | 10/10 | +0,030 | 0,0809 | 0,0376 | +0,84 | 9/10 / 0,0238 | không |
| Coverage | MAPPO-DGAT vs MAPPO-GRU | 10/10 | +0,014 | 0,3692 | 0,5708 | +0,42 | 5/10 / 0,3458 | không |

Độ khó khối bản đồ test theo seed (VDR trung bình 5 phương pháp không ngẫu nhiên): seed 0: 0,653, seed 1: 0,658, seed 2: 0,695, seed 3: 0,585, seed 4: 0,649, seed 5: 0,637, seed 6: 0,602, seed 7: 0,630, seed 8: 0,575, seed 9: 0,641

![Hai đợt seed và gộp — medium](assets/giai-doan-24/medium/fig_batches_medium.png)

![Giá trị từng seed — medium](assets/giai-doan-24/medium/fig_perseed_medium.png)

![Learning curve — medium](assets/giai-doan-24/medium/fig_curves_medium.png)

Dữ liệu thô: `assets/giai-doan-24/medium/per_seed_medium.csv`, `summary_medium_*.csv`, `tests_medium.csv`.
<!-- /AUTO:rep-medium -->

<!-- AUTO:rep-hard -->
### Kết quả tự động — hard (cập nhật 12/12/2026 23:37)

Trạng thái dữ liệu: đợt A = seed 0–4, đợt B = seed 5–9; đợt B đã có Random Walk 5/5, Greedy 5/5, MADDPG 5/5, MAPPO-MLP 5/5, MAPPO-GRU 5/5, MAPPO-GCN 5/5, MAPPO-GAT 5/5, MAPPO-DGAT 5/5 — **đầy đủ**.

**VDR theo đợt** (mean ± sd liên-seed; p = Welch đợt A vs B):

| Phương pháp | Đợt A | Đợt B | Δ (B−A) | p | Gộp |
|---|---|---|---|---|---|
| Random Walk | 0,081 ± 0,024 | 0,079 ± 0,037 (n=5) | -0,002 | 0,94 | 0,080 ± 0,030 (n=10) |
| Greedy | 0,403 ± 0,032 | 0,357 ± 0,037 (n=5) | -0,046 | 0,07 | 0,380 ± 0,041 (n=10) |
| MADDPG | 0,035 ± 0,035 | 0,069 ± 0,049 (n=5) | +0,034 | 0,24 | 0,052 ± 0,044 (n=10) |
| MAPPO-MLP | 0,382 ± 0,033 | 0,341 ± 0,061 (n=5) | -0,041 | 0,23 | 0,362 ± 0,051 (n=10) |
| MAPPO-GRU | 0,358 ± 0,059 | 0,339 ± 0,051 (n=5) | -0,019 | 0,61 | 0,349 ± 0,053 (n=10) |
| MAPPO-GCN | 0,438 ± 0,016 | 0,443 ± 0,054 (n=5) | +0,005 | 0,86 | 0,440 ± 0,038 (n=10) |
| MAPPO-GAT | 0,417 ± 0,023 | 0,401 ± 0,044 (n=5) | -0,016 | 0,50 | 0,409 ± 0,034 (n=10) |
| MAPPO-DGAT | 0,345 ± 0,042 | 0,328 ± 0,035 (n=5) | -0,017 | 0,50 | 0,337 ± 0,038 (n=10) |

**Coverage theo đợt** (mean ± sd liên-seed; p = Welch đợt A vs B):

| Phương pháp | Đợt A | Đợt B | Δ (B−A) | p | Gộp |
|---|---|---|---|---|---|
| Random Walk | 0,041 ± 0,002 | 0,040 ± 0,002 (n=5) | -0,001 | 0,25 | 0,040 ± 0,002 (n=10) |
| Greedy | 0,287 ± 0,011 | 0,285 ± 0,025 (n=5) | -0,002 | 0,89 | 0,286 ± 0,018 (n=10) |
| MADDPG | 0,034 ± 0,045 | 0,066 ± 0,047 (n=5) | +0,033 | 0,29 | 0,050 ± 0,047 (n=10) |
| MAPPO-MLP | 0,286 ± 0,019 | 0,271 ± 0,025 (n=5) | -0,014 | 0,34 | 0,278 ± 0,022 (n=10) |
| MAPPO-GRU | 0,267 ± 0,010 | 0,270 ± 0,004 (n=5) | +0,003 | 0,50 | 0,269 ± 0,007 (n=10) |
| MAPPO-GCN | 0,312 ± 0,013 | 0,327 ± 0,020 (n=5) | +0,015 | 0,21 | 0,320 ± 0,018 (n=10) |
| MAPPO-GAT | 0,302 ± 0,009 | 0,296 ± 0,018 (n=5) | -0,006 | 0,56 | 0,299 ± 0,014 (n=10) |
| MAPPO-DGAT | 0,243 ± 0,017 | 0,252 ± 0,018 (n=5) | +0,009 | 0,45 | 0,248 ± 0,017 (n=10) |

**Kiểm định gộp** (Welch t / Mann–Whitney / Cohen's d; theo cặp seed = cùng bộ bản đồ test; α' Bonferroni = 0,0167 cho 3 so sánh với MLP):

| Chỉ số | So sánh | n | Δ | p Welch | p MW | d | Theo cặp: thắng / p | Bonferroni |
|---|---|---|---|---|---|---|---|---|
| VDR | MAPPO-GCN vs MAPPO-MLP | 10/10 | +0,078 | 0,0012 | 0,0028 | +1,75 | 10/10 / 0,0001 | đạt |
| VDR | MAPPO-GAT vs MAPPO-MLP | 10/10 | +0,047 | 0,0273 | 0,0376 | +1,09 | 9/10 / 0,0094 | * |
| VDR | MAPPO-DGAT vs MAPPO-MLP | 10/10 | -0,025 | 0,2278 | 0,1859 | -0,56 | 5/10 / 0,2209 | không |
| VDR | MAPPO-DGAT vs MAPPO-GAT | 10/10 | -0,072 | 0,0003 | 0,0017 | -2,01 | 2/10 / 0,0040 | đạt |
| VDR | MAPPO-GAT vs MAPPO-GCN | 10/10 | -0,031 | 0,0676 | 0,0640 | -0,87 | 1/10 / 0,0217 | không |
| VDR | MAPPO-DGAT vs MAPPO-GCN | 10/10 | -0,103 | 0,0000 | 0,0006 | -2,74 | 0/10 / 0,0001 | đạt |
| VDR | MAPPO-GCN vs Greedy | 10/10 | +0,060 | 0,0031 | 0,0058 | +1,53 | 9/10 / 0,0037 | đạt |
| VDR | MAPPO-GAT vs Greedy | 10/10 | +0,029 | 0,1047 | 0,0890 | +0,77 | 6/10 / 0,1229 | không |
| VDR | MAPPO-MLP vs Greedy | 10/10 | -0,018 | 0,3855 | 0,5708 | -0,40 | 4/10 / 0,2421 | không |
| VDR | MAPPO-DGAT vs Greedy | 10/10 | -0,043 | 0,0237 | 0,0312 | -1,11 | 2/10 / 0,0207 | * |
| VDR | MAPPO-GRU vs MAPPO-MLP | 10/10 | -0,013 | 0,5831 | 0,6232 | -0,25 | 3/10 / 0,4177 | không |
| VDR | MAPPO-GCN vs MAPPO-GRU | 10/10 | +0,091 | 0,0004 | 0,0013 | +1,99 | 10/10 / 0,0004 | đạt |
| VDR | MAPPO-GAT vs MAPPO-GRU | 10/10 | +0,060 | 0,0085 | 0,0140 | +1,35 | 8/10 / 0,0069 | đạt |
| VDR | MAPPO-DGAT vs MAPPO-GRU | 10/10 | -0,012 | 0,5648 | 0,5708 | -0,26 | 3/10 / 0,5382 | không |
| Coverage | MAPPO-GCN vs MAPPO-MLP | 10/10 | +0,042 | 0,0002 | 0,0006 | +2,06 | 9/10 / 0,0011 | đạt |
| Coverage | MAPPO-GAT vs MAPPO-MLP | 10/10 | +0,020 | 0,0257 | 0,0452 | +1,11 | 9/10 / 0,0107 | * |
| Coverage | MAPPO-DGAT vs MAPPO-MLP | 10/10 | -0,031 | 0,0031 | 0,0046 | -1,54 | 2/10 / 0,0141 | đạt |
| Coverage | MAPPO-DGAT vs MAPPO-GAT | 10/10 | -0,051 | 0,0000 | 0,0002 | -3,31 | 0/10 / 0,0000 | đạt |
| Coverage | MAPPO-GAT vs MAPPO-GCN | 10/10 | -0,021 | 0,0084 | 0,0091 | -1,33 | 1/10 / 0,0039 | đạt |
| Coverage | MAPPO-DGAT vs MAPPO-GCN | 10/10 | -0,072 | 0,0000 | 0,0002 | -4,15 | 0/10 / 0,0000 | đạt |
| Coverage | MAPPO-GCN vs Greedy | 10/10 | +0,034 | 0,0005 | 0,0013 | +1,89 | 9/10 / 0,0009 | đạt |
| Coverage | MAPPO-GAT vs Greedy | 10/10 | +0,013 | 0,0910 | 0,1041 | +0,80 | 7/10 / 0,0280 | không |
| Coverage | MAPPO-MLP vs Greedy | 10/10 | -0,008 | 0,4120 | 0,4727 | -0,38 | 4/10 / 0,1528 | không |
| Coverage | MAPPO-DGAT vs Greedy | 10/10 | -0,038 | 0,0001 | 0,0008 | -2,18 | 0/10 / 0,0002 | đạt |
| Coverage | MAPPO-GRU vs MAPPO-MLP | 10/10 | -0,010 | 0,2113 | 0,1212 | -0,59 | 2/10 / 0,1761 | không |
| Coverage | MAPPO-GCN vs MAPPO-GRU | 10/10 | +0,051 | 0,0000 | 0,0002 | +3,80 | 10/10 / 0,0000 | đạt |
| Coverage | MAPPO-GAT vs MAPPO-GRU | 10/10 | +0,030 | 0,0000 | 0,0002 | +2,79 | 10/10 / 0,0002 | đạt |
| Coverage | MAPPO-DGAT vs MAPPO-GRU | 10/10 | -0,021 | 0,0040 | 0,0036 | -1,59 | 0/10 / 0,0059 | đạt |

Độ khó khối bản đồ test theo seed (VDR trung bình 5 phương pháp không ngẫu nhiên): seed 0: 0,392, seed 1: 0,392, seed 2: 0,407, seed 3: 0,409, seed 4: 0,385, seed 5: 0,404, seed 6: 0,399, seed 7: 0,393, seed 8: 0,333, seed 9: 0,342

![Hai đợt seed và gộp — hard](assets/giai-doan-24/hard/fig_batches_hard.png)

![Giá trị từng seed — hard](assets/giai-doan-24/hard/fig_perseed_hard.png)

![Learning curve — hard](assets/giai-doan-24/hard/fig_curves_hard.png)

Dữ liệu thô: `assets/giai-doan-24/hard/per_seed_hard.csv`, `summary_hard_*.csv`, `tests_hard.csv`.
<!-- /AUTO:rep-hard -->

<!-- AUTO:zero-shot -->
### Kết quả tự động — zero-shot (cập nhật 12/12/2026 23:36)

**Zero-shot fixed-map — easy** (VDR trung bình theo N; N huấn luyện = 4):

| Phương pháp | seed | N=2 | N=4 | N=6 | N=8 | N=12 |
|---|---|---|---|---|---|---|
| MAPPO-MLP | 10 | 0,655 | 0,882 | 0,939 | 0,986 | 0,995 |
| MAPPO-GRU | 10 | 0,647 | 0,903 | 0,948 | 0,974 | 0,985 |
| MAPPO-GCN | 10 | 0,726 | 0,924 | 0,989 | 0,981 | 0,994 |
| MAPPO-GAT | 10 | 0,733 | 0,925 | 0,965 | 0,983 | 0,989 |
| MAPPO-DGAT | 10 | 0,740 | 0,898 | 0,967 | 0,982 | 0,982 |
Bản đồ theo N: N=2: 50×50, nạn nhân [3, 5], N=4: 50×50, nạn nhân [3, 5], N=6: 50×50, nạn nhân [3, 5], N=8: 50×50, nạn nhân [3, 5], N=12: 50×50, nạn nhân [3, 5]

**Zero-shot fixed-map — medium** (VDR trung bình theo N; N huấn luyện = 8):

| Phương pháp | seed | N=4 | N=6 | N=8 | N=10 | N=12 | N=16 |
|---|---|---|---|---|---|---|---|
| MAPPO-MLP | 10 | 0,418 | 0,630 | 0,675 | 0,774 | 0,847 | 0,871 |
| MAPPO-GRU | 10 | 0,408 | 0,511 | 0,656 | 0,813 | 0,806 | 0,823 |
| MAPPO-GCN | 10 | 0,436 | 0,601 | 0,769 | 0,795 | 0,836 | 0,861 |
| MAPPO-GAT | 10 | 0,446 | 0,629 | 0,682 | 0,766 | 0,795 | 0,867 |
| MAPPO-DGAT | 10 | 0,424 | 0,559 | 0,664 | 0,786 | 0,848 | 0,848 |
Bản đồ theo N: N=4: 100×100, nạn nhân [5, 8], N=6: 100×100, nạn nhân [5, 8], N=8: 100×100, nạn nhân [5, 8], N=10: 100×100, nạn nhân [5, 8], N=12: 100×100, nạn nhân [5, 8], N=16: 100×100, nạn nhân [5, 8]

**Zero-shot fixed-map — hard** (VDR trung bình theo N; N huấn luyện = 16):

| Phương pháp | seed | N=8 | N=12 | N=16 | N=20 | N=24 |
|---|---|---|---|---|---|---|
| MAPPO-MLP | 10 | 0,266 | 0,273 | 0,340 | 0,426 | 0,465 |
| MAPPO-GRU | 10 | 0,233 | 0,286 | 0,314 | 0,372 | 0,460 |
| MAPPO-GCN | 10 | 0,286 | 0,335 | 0,446 | 0,506 | 0,558 |
| MAPPO-GAT | 10 | 0,260 | 0,319 | 0,386 | 0,521 | 0,520 |
| MAPPO-DGAT | 10 | 0,210 | 0,259 | 0,329 | 0,385 | 0,428 |
Bản đồ theo N: N=8: 200×200, nạn nhân [8, 12], N=12: 200×200, nạn nhân [8, 12], N=16: 200×200, nạn nhân [8, 12], N=20: 200×200, nạn nhân [8, 12], N=24: 200×200, nạn nhân [8, 12]

![Zero-shot fixed-map](assets/giai-doan-24/zero_shot/fig_zeroshot_fixed_map.png)

**Zero-shot density-controlled — easy** (VDR trung bình theo N; N huấn luyện = 4):

| Phương pháp | seed | N=2 | N=4 | N=6 | N=8 | N=12 |
|---|---|---|---|---|---|---|
| MAPPO-MLP | 10 | 0,785 | 0,860 | 0,884 | 0,862 | 0,849 |
| MAPPO-GRU | 10 | 0,815 | 0,883 | 0,840 | 0,850 | 0,801 |
| MAPPO-GCN | 10 | 0,890 | 0,917 | 0,916 | 0,895 | 0,905 |
| MAPPO-GAT | 10 | 0,875 | 0,884 | 0,889 | 0,881 | 0,870 |
| MAPPO-DGAT | 10 | 0,830 | 0,870 | 0,858 | 0,857 | 0,844 |
Bản đồ theo N: N=2: 35×35, nạn nhân [2, 2], N=4: 50×50, nạn nhân [3, 5], N=6: 61×61, nạn nhân [4, 8], N=8: 71×71, nạn nhân [6, 10], N=12: 87×87, nạn nhân [9, 15]

**Zero-shot density-controlled — medium** (VDR trung bình theo N; N huấn luyện = 8):

| Phương pháp | seed | N=4 | N=6 | N=8 | N=10 | N=12 | N=16 |
|---|---|---|---|---|---|---|---|
| MAPPO-MLP | 10 | 0,632 | 0,647 | 0,697 | 0,711 | 0,678 | 0,626 |
| MAPPO-GRU | 10 | 0,561 | 0,584 | 0,660 | 0,656 | 0,607 | 0,575 |
| MAPPO-GCN | 10 | 0,632 | 0,669 | 0,696 | 0,760 | 0,713 | 0,625 |
| MAPPO-GAT | 10 | 0,587 | 0,627 | 0,649 | 0,724 | 0,689 | 0,568 |
| MAPPO-DGAT | 10 | 0,627 | 0,647 | 0,644 | 0,708 | 0,705 | 0,548 |
Bản đồ theo N: N=4: 71×71, nạn nhân [2, 4], N=6: 87×87, nạn nhân [4, 6], N=8: 100×100, nạn nhân [5, 8], N=10: 112×112, nạn nhân [6, 10], N=12: 122×122, nạn nhân [8, 12], N=16: 141×141, nạn nhân [10, 16]

**Zero-shot density-controlled — hard** (VDR trung bình theo N; N huấn luyện = 16):

| Phương pháp | seed | N=8 | N=12 | N=16 | N=20 | N=24 |
|---|---|---|---|---|---|---|
| MAPPO-MLP | 10 | 0,318 | 0,293 | 0,354 | 0,352 | 0,430 |
| MAPPO-GRU | 10 | 0,315 | 0,282 | 0,336 | 0,310 | 0,444 |
| MAPPO-GCN | 10 | 0,404 | 0,402 | 0,401 | 0,399 | 0,509 |
| MAPPO-GAT | 10 | 0,419 | 0,330 | 0,394 | 0,405 | 0,472 |
| MAPPO-DGAT | 10 | 0,327 | 0,269 | 0,334 | 0,312 | 0,409 |
Bản đồ theo N: N=8: 141×141, nạn nhân [4, 6], N=12: 173×173, nạn nhân [6, 9], N=16: 200×200, nạn nhân [8, 12], N=20: 224×224, nạn nhân [10, 15], N=24: 245×245, nạn nhân [12, 18]

![Zero-shot density-controlled](assets/giai-doan-24/zero_shot/fig_zeroshot_density.png)
<!-- /AUTO:zero-shot -->

---

[← Giai đoạn 23](giai-doan-23-ablation-ham-thuong-medium-gcn-26-09-2026.md) · [↑ Mục lục](../EXPERIMENT_LOG.md)
