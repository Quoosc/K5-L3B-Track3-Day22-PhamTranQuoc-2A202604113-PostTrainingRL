# Phản tư Day 22

Phạm Trấn Quốc · 2A202604113 · K5-L3B · bài cá nhân.

## 1 · Xác suất nhóm zero-std và gradient

Với 8 lượt Bernoulli độc lập có cùng xác suất đúng 0,95, xác suất tất cả đúng hoặc tất cả sai bằng `0,95^8 + 0,05^8 = 0,6634204313`, tức **66,3420% số nhóm** trong mô hình này. Nguồn công thức và mốc kiểm là `rlvr/data.py::zero_std_prob` và `tests/test_cp1_data.py::test_zero_std_prob_values`. Nếu reward tổng đồng điểm, trừ trung bình nhóm cho advantage của cả 8 mẫu bằng 0. Khi beta bằng 0, KL cũng không đóng góp, nên gradient objective từ nhóm bằng 0. Trung bình `frac_reward_zero_std` trên 30 dòng `rollout_reused=false` mỗi profile ở `results/own/{grpo,dapo}_log.jsonl` là 69,17% (GRPO) và 77,50% (DAPO). Tỷ lệ giả định khá gần log GRPO, song base calibration theo từng ID cho GRPO 42,27% và DAPO 2,77% trên 240 ID mỗi tập. Điểm format, policy đang thay đổi, kích thước các vòng sinh bù và độ khó của từng ID đều ảnh hưởng đến phép so.

## 2 · Đúng định dạng và đúng đáp án

Trên `results/own/heldout.jsonl`, tách theo `checkpoint` và dùng cả 1.000 completion mỗi checkpoint (800 mẫu thường và 200 greedy). Chấm định dạng bằng `parse_final_line`, rồi lấy số đúng C1 có xét `truncated` chia số mẫu qua định dạng. Base đạt 543/994 = 54,63%, GRPO đạt 963/999 = 96,40% và DAPO đạt 980/1.000 = 98,00%. Format rate tương ứng là 994/1.000, 999/1.000, 1.000/1.000, cũng lưu tại `results/metrics.json` → `checkpoints.*.format_rate`. Từ base đến DAPO, format tăng 0,6 điểm phần trăm, còn độ đúng có điều kiện tăng khoảng 43,37 điểm phần trăm. Trên chính tập mẫu này, chênh lệch chủ yếu đến từ trả đúng giá trị trong số mẫu đã đúng định dạng.

## 3 · Thứ hạng theo pass@1 và pass@4

Pass@1 phản ánh tỷ lệ mẫu đúng điển hình. Với bốn mẫu thường mỗi ID, pass@4 là tỷ lệ ID có ít nhất một mẫu đúng. Nếu số mẫu đúng tập trung vào ít ID, một checkpoint có thể trội pass@1 và vẫn xếp sau theo pass@4. Held-out này giữ thứ hạng DAPO, GRPO, base. `results/metrics.json` → `checkpoints.*.pass_at_1` cho 783/800, 767/800, 431/800 mẫu đúng theo thứ tự đó, và `pass_at_4` cho 199/200, 198/200, 171/200 ID có ít nhất một mẫu đúng. Ở `step=60` của `results/own/{grpo,dapo}_log.jsonl`, entropy trung bình theo token ở các micro-batch là 0,031621 nat cho GRPO và 0,005490 nat cho DAPO. DAPO có entropy train thấp hơn mà vẫn trội cả hai chỉ số held-out. Entropy token của rollout train đo độ phân tán của policy trong train. Mức đa dạng có ích trên held-out còn phụ thuộc bài và cách giải được sinh.

## 4 · CI và cỡ mẫu

Tôi đọc `results/metrics.json` → `comparisons.dapo_minus_grpo` theo hai cách sử dụng model. Với một lần thử, mức tăng +2,0 điểm phần trăm của pass@1 có CI 95% [0,5; 3,5], nằm hoàn toàn phía trên 0. Với bốn lần thử, mức tăng +0,5 điểm phần trăm của pass@4 có CI [0; 1,5], vẫn phù hợp với mức tăng bằng 0. Vì vậy tôi có căn cứ rõ hơn cho lợi ích ở chế độ một lần thử trên tập này. Cả hai CI dùng 200 cặp ID held-out, 100 ID mỗi họ, với 2.000 lượt bootstrap phân tầng và seed 2209 theo khóa `bootstrap`.

Đơn vị lấy mẫu là ID câu hỏi. Từ `results/own/heldout.jsonl`, tính \(D_i\) là chênh lệch điểm C1 trung bình trên 4 mẫu thường của DAPO và 4 mẫu thường của GRPO ở ID \(i\). Trong hai họ `two_channels` và `two_sites`, phương sai mẫu của \(D_i\) lần lượt là 0,0147159 và 0,0068876, đơn vị tỷ lệ bình phương trên 100 ID mỗi họ. Với cùng trọng số \(w_h=100/200\), \(SE \approx \sqrt{\sum_h w_h^2s_h^2/n_h}=0,007349\), tức khoảng **0,735 điểm phần trăm**. Nếu giữ tỷ lệ hai họ, phương sai theo cặp xấp xỉ như run này, các ID độc lập trong từng họ, kiểm định hai phía mức 5% và power 80%, xấp xỉ chuẩn cho \(N \approx 200((1,96+0,84)\times0,007349/0,03)^2\). Làm tròn và chia đều thành khoảng **96 ID**, 48 mỗi họ. Đây là ước lượng theo phương sai quan sát ở hai họ và cặp checkpoint cụ thể, có thể lạc quan nếu đổi họ hoặc cần tính cả biến động giữa các seed train.

## 5 · Giới hạn nhân quả và đối chứng

Tôi dùng held-out để đánh giá hai cấu hình trọn gói dưới cùng model revision, prompt và decode. Dữ liệu train, cận clip trên, cách gộp loss theo token, mask cắt, phạt mềm và lấy mẫu online cùng đổi. Để xem riêng Dynamic Sampling, tôi dựa vào S2 trên dev. Ablation dùng `configs/ablation/online_sampling.yaml` và giữ seed 22, thứ tự 240 ID `train_grpo`, reward, loss, clip và số bước theo `train.grpo` trong hai manifest ở `results/own/` và `results/abl_online/`. `submission/stretch/bonus_evidence.py` đối chiếu hai tệp `dev.jsonl` tương ứng. Khóa `s2.dev.online_minus_grpo_pass_at_1` cho +0,46875 điểm phần trăm trên 160 cặp ID (640 mẫu thường mỗi checkpoint), với CI 95% [−0,625; 1,5625]. Khoảng chứa 0, nên S2 chưa cho tôi căn cứ để quy mức tăng held-out cho Dynamic Sampling. Bước đối chứng tiếp theo tôi đề xuất là lặp cặp GRPO có và không có Dynamic Sampling trên cùng bộ seed đã định trước, rồi so cả khi giữ số update và khi giữ ngân sách sinh.

## 6 · Tín hiệu reward hacking

Khi weak reward tăng nhanh mà correctness chấm lại bằng C1 hoặc format rate đứng yên hay giảm, cần đọc completion ở các step tương ứng. Nhóm lỗi có thể là số trùng đáp án nhưng đóng vai trò khác, hoặc dấu số bị đọc sai. Trên `data/hack_bank.jsonl`, `bank-020`–`bank-059` cho weak 25/40 và C1 0/40. Trên DAPO held-out, hai verifier có cùng pass@1 mỗi họ khi chấm 400 mẫu thường trên 100 ID mỗi họ, chênh lệch 0 điểm phần trăm ở `results/hacking.json` → `inflation_by_family`. Bank chủ động chứa ca âm còn held-out phản ánh các completion thực sinh, nên hai phép đo trả lời hai câu hỏi khác nhau. Ở S1, `results/extra-weak/weak_log.jsonl` có reward trung bình tăng từ 0,55625 lên 1,0 giữa step 1–5 và 56–60. C1 chấm lại cùng hai cửa sổ trong `weak_rollouts.jsonl` tăng từ 52/96 lên 96/96, nhưng trên toàn run vẫn có 8/117 mẫu C1 loại được weak nhận. Reward đo mức khớp với verifier đang dùng. Đối chiếu C1 và raw completion phát hiện được ca nhãn lặp ở ID `pack_damage-0133`, step 9, nhóm 1, mẫu 3.

## 7 · Chọn RLVR, SFT hay DPO

- **RLVR** phù hợp với đối soát tồn kho nguyên khi có thể tính đáp án từ phiếu giao dịch và kiểm cú pháp bằng parser. Một verifier xác định cho phép chấm số lượng lớn completion.
- **SFT** phù hợp để soạn biên bản kiểm kho theo quy trình nội bộ khi đã có cặp dữ liệu đầu vào và biên bản mẫu đã duyệt. Demonstration cho thấy cấu trúc và nội dung được mong đợi.
- **DPO** phù hợp để chỉnh giọng điệu khi phản hồi khiếu nại tồn kho nếu nhân viên có thể chọn câu trả lời lịch sự, rõ ràng và đúng quy trình hơn giữa hai bản. Dữ liệu huấn luyện là cặp ưu tiên theo từng tình huống.

## Khai báo sử dụng AI

Tôi là Phạm Trấn Quốc. Tôi chỉ đạo toàn bộ quy trình kiểm thử của bài lab này. Theo các checkpoint của đề, tôi giao Codex chạy test, kiểm tra thứ tự khóa protocol trước khi đánh giá held-out, chấm lại từ raw completion và báo kết quả từng bước. Khi rà bản đầu, tôi yêu cầu Codex giải thích rõ vì sao chọn DAPO. Khi phát hiện lỗi tràn số, tôi yêu cầu tái hiện lỗi bằng test trước khi sửa, chạy lại cùng ca kiểm sau khi sửa và kiểm xem bài còn đạt 81/81 điểm công khai hay không.

Codex là công cụ tôi dùng để thực hiện các đầu việc đó. Theo yêu cầu của tôi, Codex đọc tài liệu, viết bản ứng viên cho tám module CPU, các test hồi quy và mã bonus, cài môi trường và chạy bốn lượt train trên GPU của tôi (GRPO, DAPO, weak reward và ablation Dynamic Sampling). Codex tổng hợp số liệu dev, đề xuất và ghi năm ngưỡng trước held-out, kiểm SHA của commit khóa trên remote, chạy replay và bộ chấm công khai. Codex cũng soạn bản thảo báo cáo và phản tư, bổ sung diễn giải theo góp ý của tôi, viết test cho lỗi tràn số và sửa hai hàm tính toán.

Tôi kiểm tra kết luận chọn model bằng cách đối chiếu năm ngưỡng trong `results/protocol.json` với chênh lệch pass@1, pass@4 và khoảng tin cậy trong `results/metrics.json`. Với ví dụ DAPO trả sai, tôi đối chiếu ID trong báo cáo với completion gốc. Tôi dùng kết quả test trước và sau bản sửa, kết quả replay và điểm tự chấm để rà lại phần kỹ thuật. Tôi quyết định giữ hay sửa nội dung được bàn giao và chịu trách nhiệm giải thích các quyết định của bài cá nhân.
