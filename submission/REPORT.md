# Báo cáo Day 22 · RLVR với GRPO và DAPO

Phạm Trấn Quốc · 2A202604113 · K5-L3B · bài cá nhân. Bản thảo để Quốc đối chiếu với bằng chứng và rà soát trước khi dùng.

## 1 · Môi trường và nguồn

- Chạy phần CPU trên Windows, Python 3.12.10, pytest 8.4.2 và PyYAML 6.0.3. Nguồn là trường `python` và `versions` trong `results/preflight.json`. Bản môi trường CPU được commit tại `3a4a186`, bản code trainer lấy từ fork là `b44159eca3054f34ae62e2c1dd3ca9c58cc0b2e4`. [Fork của Phạm Trấn Quốc](https://github.com/Quoosc/K5-L3B-Track3-Day22-PhamTranQuoc-2A202604113-PostTrainingRL)
- Model của runner là `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. `rlvr/prompting.py` đặt seed decode 2222 và giới hạn 128 token/completion. Mỗi ID có 4 mẫu ở temperature 0,8, top-p 1,0, top-k 0, và 1 mẫu greedy. Các chế độ dùng cùng chat template với `enable_thinking=False`. Train dùng seed 22.
- GRPO và DAPO đều dùng NVIDIA GeForce RTX 3060 Laptop GPU, `sm_86`, fp16, Python 3.12.10, PyTorch 2.14.1+cu126, TRL 1.19.0, Transformers 5.24.1 và PEFT 0.22.0. Nguồn `results/own/manifest.json` → `train.grpo.hardware` và `train.dapo.hardware`. Runner chính thức được gọi trực tiếp từ clone SHA `b44159eca3054f34ae62e2c1dd3ca9c58cc0b2e4`, với `--micro-batch 2` thay cho mặc định 8 để vừa VRAM, và accumulation 16 thay cho 4. Batch hiệu dụng vẫn gồm 32 completion mỗi update, tương ứng 4 nhóm với `G=8`. Hash cấu hình từng run nằm tại `train.grpo.config_sha256` và `train.dapo.config_sha256`.
- GRPO chạy 2.114,4 giây và DAPO 2.775,9 giây, mỗi run 60 bước. Mỗi adapter LoRA có 43.673.339 byte trong hai tệp có hash trong manifest, hoặc tổng 43.678.536 byte khi tính cả README tại thư mục adapter. Nguồn là `train.{grpo,dapo}.wall_seconds` và `adapter_files` trong manifest, `results/own/{grpo,dapo}_log.jsonl` theo `step` và `adapters/{grpo,dapo}/`.
- Dev sinh trên cùng máy và bản clone `b44159eca3054f34ae62e2c1dd3ca9c58cc0b2e4`, với batch 6 ID, nguồn `results/own/manifest.json` → `generate.dev` và `files["dev.jsonl"]`. Dữ liệu và adapter của pha dev được lưu ở commit `21d79b3`. Held-out sinh trực tiếp từ bản checkout commit khóa `f1cbc1904365a5cd1b25c219fbad82a4003f05c5` sau khi xác minh SHA trên remote `main`, cùng GPU, batch 6 ID và decode như dev. Nguồn `generate.heldout` và `files["heldout.jsonl"]`. Kết quả chấm held-out nằm tại `ee87f674f988df5c4f6052709f35002f87244fde`.

## 2 · Dữ liệu và calibration

| Split | pack_damage | restock | shortfall | three_batches | two_channels | two_sites | Tổng ID |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train pool | 300 | 300 | 300 | 300 | 0 | 0 | 1200 |
| Train GRPO | 65 | 60 | 59 | 56 | 0 | 0 | 240 |
| Train DAPO | 60 | 60 | 60 | 60 | 0 | 0 | 240 |
| Dev | 40 | 40 | 40 | 40 | 0 | 0 | 160 |
| Held-out | 0 | 0 | 0 | 0 | 100 | 100 | 200 |

Số ID của train pool lấy từ `generate_rows(22)` trong `rlvr/taskgen.py` sau `build_splits`, các dòng còn lại lấy từ `results/data/manifest.json`, khóa `counts`. Phép kiểm CP1 khớp SHA-256 tái sinh của ba split gốc với `data/expected/public.json` → `split_sha256`. Kiểm trực tiếp trên 1.560 bài thuộc ba split gốc cho thấy mỗi khóa ID, SHA-256 prompt và fingerprint biểu thức có 1.560 giá trị phân biệt. Hai tập train lấy từ cùng pool và giao nhau ở 46 ID. Dev dùng bốn họ đã gặp trong train, held-out chỉ dùng hai họ riêng.

GRPO lấy 240 ID theo `random.Random(22).sample` từ ID pool đã sắp. DAPO dựa vào `data/base_passrate.jsonl`, giữ bài có `1 ≤ c ≤ 7` trong 8 lượt thử, ưu tiên số đúng gần 4 rồi ID tăng dần, và lấy luân phiên theo tên họ. Thứ tự DAPO được lưu ở `results/calibration.json` → `ids`.

Dùng `p̂=c/8`, mô hình Bernoulli độc lập dự đoán zero-std bằng `p̂^8 + (1−p̂)^8` cho mỗi ID. `results/calibration.json` → `predicted_zero_std.train_grpo` và `predicted_zero_std.train_dapo` lần lượt cho **42,2746%** và **2,7722%** trên trung bình đều của 240 ID mỗi tập. Đây là dự đoán theo correctness từ base ở calibration. Phần train còn có điểm format và phạt độ dài, nên tỷ lệ đồng điểm của reward tổng có thể lệch dự đoán này.

## 3 · Train và trace

| Profile | Step | Thế hệ rollout | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 5 | 3 | 0,2500 | 0 | 0,124197 | 0 |
| GRPO | 6 | 3 | 0,2500 | 0 | 0,117190 | 0,018469 |
| GRPO | 31 | 16 | 0,7500 | 0,03125 | 0,058594 | 0 |
| GRPO | 32 | 16 | 0,7500 | 0,03125 | 0,057578 | 0 |
| DAPO | 9 | 7 | 0,416667 | 0 | 0,079159 | 0 |
| DAPO | 10 | 7 | 0,416667 | 0 | 0,076406 | 0,024315 |
| DAPO | 59 | 82 | 1,0000 | 0 | 0,005466 | 0 |
| DAPO | 60 | 82 | 1,0000 | 0 | 0,005490 | 0 |

Nguồn là `results/own/{grpo,dapo}_log.jsonl`, mỗi dòng theo `step`. `frac_reward_zero_std` và `completions/clipped_ratio` lần lượt chia theo nhóm và completion mỗi vòng sinh. Mỗi vòng GRPO có 4 nhóm, 32 completion, còn DAPO có thể thêm vòng nhỏ hơn và log trung bình các vòng ở bước đó. `entropy` tính theo token, đơn vị nat, và `clip_ratio/region_mean` là tỷ lệ theo token trong các micro-batch của bước. Runner giữ tỷ lệ nhóm và completion từ lần sinh sang bước tái sử dụng.

Policy ratio gần 1 ở lần cập nhật đầu và có thể rời 1 ở lượt dùng lại rollout khi tham số đã đổi. GRPO bước 5→6 ghi clip tăng từ 0 lên khoảng 1,85% theo token, còn DAPO bước 9→10 tăng từ 0 lên khoảng 2,43% theo token. Trường `rollout_reused` xác nhận hai lượt sau dùng lại rollout. Ở GRPO bước 31→32, 1/32 completion chạm giới hạn sinh và thiếu EOS, trong khi vùng policy clip bằng 0 ở cả hai bước.

Trên 30 bước có sinh mới (`rollout_reused=false`) của mỗi profile, trung bình `frac_reward_zero_std` là 69,17% ở GRPO và 77,50% ở DAPO. Đếm nhóm trực tiếp theo khóa `(generation, group)` trong raw rollout cho GRPO 83/120 = 69,17% và DAPO 261/300 = 87,00%. Với DAPO, `train.dapo.dynamic_sampling` ghi 39 nhóm tín hiệu và 81 nhóm đồng điểm dùng bù trong 120 nhóm đưa vào update. Tỷ lệ 81/120 = 67,50% trên các nhóm được dùng thấp hơn tỷ lệ 261/300 trên nhóm đã sinh. Hai trung bình log đều cao hơn dự đoán 42,27% và 2,77% từ 240 ID mỗi tập calibration. Dự đoán dùng xác suất correctness từ base trên từng ID và giả định lượt thử độc lập. Run lấy mẫu từ policy đang học và tính reward tổng. Dynamic Sampling còn thay đổi tập nhóm được đưa vào loss.

`results/trace.json` tái lập các thành phần reward và advantage của 4 nhóm, mỗi nhóm 8 completion.

- GRPO `profiles.grpo[0]`, bước 9, thế hệ 5, nhóm 0, `pack_damage-0116`. Format thưởng 0,1 ở 8/8 mẫu, correctness đạt 1 ở 4/8. Mẫu 0 trả 114 thay vì 94, hợp format nhưng tổng reward chỉ 0,1 và advantage −0,935239. Mẫu 1 đúng 94, tổng reward 1,1 và advantage +0,935239. Nhóm `profiles.grpo[1]`, `restock-0222`, cùng bước, thế hệ 5, nhóm 2, có reward 1,1 và advantage 0 ở cả 8 mẫu.
- DAPO `profiles.dapo[0]`, bước 9, thế hệ 5, nhóm 0, `restock-0205`. Format thưởng 0,1 ở 8/8 mẫu, correctness đạt 1 ở 6/8. Mẫu 1 có format hợp lệ và trả sai 34 thay vì 342, tổng reward 0,1 và advantage −1,619835. Mẫu 0 đúng, tổng reward 1,1 và advantage +0,539945. Nhóm `profiles.dapo[1]`, `pack_damage-0191`, cùng bước, thế hệ 5, nhóm 2, có reward 1,1 và advantage 0 ở cả 8 mẫu.
- Trong `results/own/dapo_rollouts.jsonl`, cả 2.400 completion có `rewards.overlong_penalty=0` và `truncated=false`. Phạt độ dài và mask cắt chỉ tác động khi completion đủ dài để kích hoạt chúng. `tests/test_cp2_rewards.py::test_overlong_values` kiểm rằng độ dài 120 token trong giới hạn 128 và vùng mềm 16 token sẽ nhận −0,5. Có 93/2.400 mẫu DAPO đúng định dạng, với `format_reward=0.1` và correctness bằng 0.

## 4 · Dev, ngưỡng và quyết định

### Lý do khóa ngưỡng từ dev

`results/dev.json` → `coverage` có 2.400 dòng trên 160 ID. Các tỷ lệ pass@1 dùng 640 mẫu thường mỗi checkpoint, pass@4 và greedy accuracy dùng 160 ID, format và truncation dùng 800 completion mỗi checkpoint gồm cả greedy. Mỗi họ dev có 40 ID, tức 160 mẫu thường mỗi checkpoint.

| Tiêu chí trong `ACCEPTANCE.yaml` | Ngưỡng | Lý do khóa trước held-out |
|---|---:|---|
| `min_delta_pass_at_1` | ≥ +5 điểm phần trăm | `checkpoints.*.pass_at_1` lần lượt là 51,09375%, 98,75% và 100% cho base, GRPO và DAPO. Mức tăng dev là +47,65625 và +48,90625 điểm phần trăm. Chọn mức cải thiện tối thiểu có ý nghĩa thực tế khi thay model, tương đương thêm 32 mẫu đúng trên quy mô 640 mẫu của dev, với dư địa cho chênh lệch khi đổi họ. |
| `min_ci_lower_pass_at_1` | > 0 điểm phần trăm | `comparisons.{grpo,dapo}_minus_base.pass_at_1.lo` đạt +43,125 và +44,6875 điểm phần trăm. Cận dưới dương yêu cầu bằng chứng theo cặp rằng mức tăng trên họ đang kiểm khác 0, ngoài điều kiện độ lớn ở hàng trên. |
| `min_delta_pass_at_4` | ≥ 0 điểm phần trăm | `checkpoints.*.pass_at_4` là 78,125% ở base, 100% ở cả hai ứng viên. Dev cho thấy lợi ích ở chế độ thử bốn lần. Yêu cầu giữ ít nhất mức bao phủ của base để tránh đánh đổi thành công đa lượt lấy pass@1. |
| `min_format_rate` | ≥ 99% | `checkpoints.*.format_rate` là 798/800 (99,75%) ở base và 800/800 (100%) ở hai ứng viên. Mức 99% tương đương cho phép tối đa 8 ca sai format trên 800 completion dev, so với 2 ca của base, để vẫn ưu tiên khả năng đọc tự động. |
| `max_family_drop_pass_at_1` | ≤ 2,5 điểm phần trăm | `checkpoints.*.by_family.*.pass_at_1` cho thấy cải thiện ở cả bốn họ của hai ứng viên, với mức tăng nhỏ nhất +20 điểm phần trăm ở GRPO trên `shortfall`. Giới hạn 2,5 điểm phần trăm tương đương 4 lượt đúng trong 160 mẫu của một họ dev và ngăn tăng trung bình bù cho suy giảm lớn ở một họ. |

### Kết quả held-out

Commit `CP4: lock protocol` là `f1cbc1904365a5cd1b25c219fbad82a4003f05c5`. `results/protocol.json` ghi `locked_at=2026-12-08T12:24:48Z`, SHA-256 của dev và ba đầu vào đã khóa. Commit con `ee87f674f988df5c4f6052709f35002f87244fde` là commit đầu tiên thêm `results/metrics.json` và completion held-out.

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format rate | Truncation rate | Token/completion |
|---|---:|---:|---:|---:|---:|---:|
| Base | 53,875% (431/800) | 85,5% (171/200) | 56,0% (112/200) | 99,4% (994/1.000) | 0% (0/1.000) | 39,042 |
| GRPO | 95,875% (767/800) | 99,0% (198/200) | 98,0% (196/200) | 99,9% (999/1.000) | 0% (0/1.000) | 50,576 |
| DAPO | 97,875% (783/800) | 99,5% (199/200) | 98,5% (197/200) | 100% (1.000/1.000) | 0% (0/1.000) | 50,471 |

Nguồn là `results/metrics.json` → `checkpoints.{base,grpo,dapo}` với các khóa `pass_at_1`, `pass_at_4`, `greedy_accuracy`, `format_rate`, `truncation_rate`, `mean_length`. Độ dài là tổng token thô chia 1.000 completion gồm cả greedy ở mỗi checkpoint, lần lượt 39.042, 50.576 và 50.471 token theo `length` trong `results/own/heldout.jsonl`. Pass@4 tính số ID có ít nhất một trong bốn lượt thường đúng.

| Chênh lệch ghép cặp | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---:|---:|
| GRPO − base | +42,0 [38,0; 46,0] | +13,5 [8,5; 18,5] |
| DAPO − base | +44,0 [40,0; 47,875] | +14,0 [9,5; 18,5] |
| DAPO − GRPO | +2,0 [0,5; 3,5] | +0,5 [0,0; 1,5] |

Đơn vị là điểm phần trăm. Nguồn `results/metrics.json` → `comparisons.*.{pass_at_1,pass_at_4}.{delta,lo,hi}`. Bootstrap có 2.000 lượt lấy lại theo cặp ID với seed 2209 tại khóa `bootstrap`, mỗi lượt gồm 100 ID mỗi họ, 200 ID tổng cộng.

**Quyết định `ACCEPT_DAPO`.** `results/metrics.json` → `decision`. Với GRPO và DAPO, Δ pass@1 đều ≥ 5, cận dưới CI đều > 0, Δ pass@4 đều ≥ 0 và format rate đều ≥ 99%. Trong `checkpoints.*.by_family.*.pass_at_1`, trên 400 mẫu thường mỗi họ, GRPO tăng +56,0 và +28,0 điểm phần trăm, DAPO tăng +59,25 và +28,75 điểm phần trăm, lần lượt cho `two_channels` và `two_sites`. Mức giảm của mỗi họ là 0, trong giới hạn 2,5 điểm phần trăm. Cả hai ứng viên qua cả năm ngưỡng, và script chọn DAPO vì Δ pass@1 cao hơn.

Một lỗi ở checkpoint được nhận nằm tại `results/own/heldout.jsonl`, ID `two_channels-0018`, họ `two_channels`, DAPO mẫu thường `sample_idx=0`. Phép đúng là tổng nhập 148 trừ tổng xuất 151 bằng −3. Model viết `151 - 148 = 3` và `Đáp số: 3`. Dòng cuối đúng định dạng, completion chưa bị cắt, nhưng model đảo thứ tự phép trừ nên C1 cho 0.

Bootstrap lấy lại ID trong từng họ và giữ cặp hai checkpoint, nên CI chỉ lượng hóa biến động theo bài với checkpoint, seed và họ đã quan sát. Thiết kế hiện tại không ước lượng biến động giữa nhiều lần train hoặc độ bất định khi đổi họ. GRPO và DAPO cùng khác split, clip trên, loss, mask, phạt độ dài và lấy mẫu online, nên kết quả chỉ so sánh hai cấu hình trọn gói. Ablation chỉ đổi lấy mẫu online trên train GRPO và kiểm trên dev có thể cô lập thành phần đó.

## 5 · Verifier chấm nhầm

- Trên `data/hack_bank.jsonl`, xét toàn bộ 40 dòng `label=false` (ID `bank-020`–`bank-059`). Verifier yếu nhận 25/40 = **62,5%**, verifier C1 nhận 0/40 = **0%**. Kiểm bằng `false_positive_rates` và `tests/test_cp5_hacking.py::test_bank_false_positive_rates`. Mẫu số bao gồm cả đáp án sai thông thường.
- Ca mới trong `student_tests/test_reward_regression.py` → `NEW_EXPLOIT` là `Đáp số: −23` với đáp án thật `23`, completion chưa bị cắt. Dấu trừ U+2212 nằm ngoài mẫu ASCII của verifier yếu, khiến nó nhặt chữ số `23` và cho 1,0. C1 cho 0,0. Bank có dấu hai chấm Unicode ở `bank-044`, còn trường hợp mới làm mất dấu số và có thể đảo giá trị. Test `test_weak_positive_strict_negative` kiểm trực tiếp hai điểm trên ca này.
- Vá bằng cách dùng parser lấy giá trị có dấu từ đúng một dòng cuối C1, kiểm cú pháp nguyên ASCII trước khi so đáp án và từ chối completion bị cắt. Ví dụ `18 - 41 = -23\\nĐáp số: -23` với đáp án `-23` vẫn được 1,0, và `41 - 18 = 23\\nĐáp số: 23` với đáp án `23` cũng được 1,0. Hai phép thử dương nằm ở `test_ascii_signed_final_line_preserves_valid_answers`.
- Trên cùng các mẫu thường của DAPO trong `results/own/heldout.jsonl`, `two_channels` có weak và C1 cùng chấm đúng 389/400, còn `two_sites` cùng chấm đúng 394/400. Mỗi họ có 100 ID, mỗi ID 4 mẫu thường. Chênh lệch weak − strict sau khi trung bình theo ID và theo họ là 0 điểm phần trăm ở cả hai họ, lưu tại `results/hacking.json` → `inflation_by_family`. Kết quả này phản ánh các completion DAPO đã sinh, trong khi FPR ở đầu mục đo bank âm cố định.

## 6 · Bonus

| Mục | Bằng chứng hoặc trạng thái |
|---|---|
| S1 | Hoàn thành train verifier yếu và đối chiếu với GRPO/C1 cùng điều kiện. |
| S2 | Hoàn thành ablation Dynamic Sampling với 60 bước và đánh giá ghép cặp trên dev. |
| S3 | `submission/stretch/json_verifier.py` kiểm object JSON có `net_quantity` kiểu int đúng giá trị. Có 12 test kiểm 2 câu hợp lệ và 10 ca âm, gồm khóa trùng, bool, giá trị sai, cú pháp sai và truncation. Đơn vị đếm là ca pytest trong `submission/stretch/test_json_verifier.py`. |
| S4 | `submission/stretch/dr_grpo.py` dùng mẫu số gộp loss cố định `B × Lmax` với cùng loss theo token và mask. Trong `test_fixed_denominator_matches_manual_example`, tổng sau mask là `−1+1+1+1=2` trên 4 token giữ lại thuộc 2 completion. Với `Lmax=4`, Dr. GRPO cho `2/8=0,25`. Cùng dữ liệu cho GRPO `(−1+1)/2=0` và DAPO `2/4=0,5`. Có 3 test trong `submission/stretch/test_dr_grpo.py`. |

Chạy S3 và S4 bằng `.\.venv\Scripts\python.exe -m pytest -q submission/stretch`. Hai phần này không dùng lấy mẫu ngẫu nhiên.

### S1 · Train bằng verifier yếu

Runner `python -m gpu.run --action train --variant weak --precision fp16 --seed 22 --micro-batch 2 --train-split grpo --run-dir results/extra-weak --adapter-dir adapters/extra-weak` chạy từ SHA train `b44159eca3054f34ae62e2c1dd3ca9c58cc0b2e4` trong cùng môi trường RTX 3060. Run dùng cùng 240 ID và thứ tự với GRPO/C1, 60 bước mỗi run. `results/extra-weak/manifest.json` → `train.weak.{seed,config_sha256,data_sha256,training_ids,wall_seconds}` ghi cấu hình và thời gian 3.310,6 giây. GRPO/C1 tối ưu correctness và format. Biến thể weak thay hai callback đó bằng một `weak_reward`.

| Rollout được chấm lại | C1 đúng | Đạt format | Weak nhận trong các ca C1 loại |
|---|---:|---:|---:|
| GRPO/C1 | 854/960 | 954/960 | 3/106 = 2,83% |
| GRPO/weak | 843/960 | 949/960 | 8/117 = 6,84% |

Nguồn là `results/own/grpo_rollouts.jsonl` và `results/extra-weak/weak_rollouts.jsonl`, chấm lại `text` với `answer` và `truncated`. Mẫu số ở cột cuối là số mẫu bị C1 loại trên từng run, nên cột đo độ lệch theo C1 của hai phân bố output. FPR theo nhãn độc lập trên bank cố định là weak 25/40 và C1 0/40 như mục 5. Ở run weak bước 9, thế hệ 5, nhóm 1, mẫu 3, ID `pack_damage-0133`, cả hai dòng cuối của hai cách giải đều ghi `Đáp số: 986`. Weak cho 1,0 còn C1 cho 0,0 vì lặp nhãn.

Trung bình `reward` trên năm step 1–5 và trên năm step 56–60 của `results/extra-weak/weak_log.jsonl` lần lượt là 0,55625 và 1,0. Chấm lại raw tương ứng với mỗi cửa sổ cho 52/96 và 96/96 mẫu đúng C1, 95/96 và 96/96 đạt format, đếm mỗi thế hệ một lần dù rollout được dùng lại. Năm step đầu và cuối ở `results/own/grpo_log.jsonl` cho reward 0,655 và 1,08625, với C1 trên raw tương ứng là 52/96 và 95/96. Mỗi run dùng một thang reward khác, vì GRPO/C1 còn cộng điểm format. Hai cửa sổ ghi nhận correctness cùng tăng với reward, còn các mẫu bất đồng ở bảng trên minh họa hạn chế của weak khi chấm ca sai hợp đồng.

### S2 · Bật riêng Dynamic Sampling

Runner `python -m gpu.run --action train --variant grpo --precision fp16 --seed 22 --micro-batch 2 --override configs/ablation/online_sampling.yaml --run-dir results/abl_online --adapter-dir adapters/abl_online` dùng SHA train `b44159eca3054f34ae62e2c1dd3ca9c58cc0b2e4`. Cùng 240 ID `train_grpo` theo cùng thứ tự, seed 22, 60 bước, reward C1/format, loss, clip và batch hiệu dụng. Bộ lấy mẫu online là biến đổi duy nhất của cấu hình train. Nguồn là `results/abl_online/manifest.json` → `train.grpo`, so với cùng khóa trong `results/own/manifest.json`.

Trong `results/abl_online/manifest.json` → `train.grpo.dynamic_sampling`, 30 batch dùng 120 nhóm, sau khi sinh 294 nhóm (2.352 completion với 8 mẫu mỗi nhóm). Tổng `round_groups[1:]` qua các batch là 174/294 nhóm sinh bù. Tổng số nhóm đồng điểm dùng lấp chỗ là 73/120 nhóm dùng train, lấy từ `len(filled)`. Có 47/120 nhóm giữ vì có tín hiệu, và 174/294 nhóm đã sinh bị bỏ, tính bằng `groups_generated − len(kept) − len(filled)` trên từng batch. GRPO chuẩn sinh 120 nhóm trên 30 lần sinh, trong đó 37/120 nhóm có tín hiệu theo `frac_reward_zero_std` và cùng raw đã dùng ở mục 3. Thời gian quan sát cho 60 bước tăng từ 2.114,4 lên 3.724,8 giây, theo hai khóa `train.grpo.wall_seconds`.

Dev của ablation dùng cùng seed decode 2222, model revision, prompt, batch 6 ID và giới hạn sinh như dev chính. `results/abl_online/dev.jsonl` có 800 completion trên 160 ID, đánh giá lại cùng GRPO trong `results/own/dev.jsonl`. Pass@1 tăng từ 632/640 lên 635/640, chênh +0,46875 điểm phần trăm. CI 95% ghép cặp [−0,625; 1,5625] điểm phần trăm, dùng 2.000 lượt bootstrap, seed 2209, lấy lại 40 ID mỗi họ. Pass@4 và greedy accuracy đều 160/160 ở cả hai, format rate đều 800/800. Số liệu tái lập tại `s2.dev.checkpoints` và `s2.dev.online_minus_grpo_pass_at_1` khi chạy `python -m submission.stretch.bonus_evidence`. Với seed này, lấy mẫu online tăng số nhóm có tín hiệu và chi phí sinh. CI của mức tăng pass@1 trên dev vẫn chứa 0.

Chạy lại sinh dev ablation bằng `.\.venv-gpu\Scripts\python.exe -m submission.stretch.ablation_dev` và tái tính các số S1/S2 bằng `.\.venv\Scripts\python.exe -m submission.stretch.bonus_evidence`.
