# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** LoiChoi
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/tdisokay2/K5-L3A-Track3-Day25-LoiChoi-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Khắc Khánh | 2A202603472 | Infra & Sweep Lead | Host Qwen3-VL-4B trên Colab T4 + ngrok, chia sẻ endpoint/API key cho nhóm; viết `find_sweet_spot` (`src/lab25/sweep.py`); chạy token sweep 4 mức tạo `token_sweep.csv`; phân tích sweet spot (mục 3 report) |
| 2 | Hồ Văn Dũng | 2A202603458 | Data & Probe Lead | Chuẩn bị & che PII 13 ảnh BYOD (`submission/images/`), gán nhãn `gold.jsonl`, hoàn thiện `src/lab25/geometry.py`, `src/lab25/probe.py`, chạy probe tạo `convention_probe.json` và hoàn thiện `submission/converter.py` |
| 3 | Kiều Văn Thắng | 2A202603424 | Core Pipeline Lead | Hoàn thiện `enforce_consistency`, chuyển toạ độ và vẽ overlay; bổ sung test consistency, chạy main tạo prediction/trace và phân tích ca chữ viết tay `inv_01` ở mục 7 report |
| 4 | Nguyễn Triều Dương | 2A202603524 | Stress Test & QA Lead | Hoàn thiện `DEFENDED_SYSTEM_PROMPT`, chạy stress baseline/defended, kiểm tra chuỗi trace, tạo overlay stress; tổng hợp abstention, ASR, Wilson CI và viết mục 5, 6, 8 report |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVanDung-2A202603458

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit):
  - Chuẩn bị bộ 13 ảnh BYOD tự tạo không vi phạm bản quyền, che đen thông tin cá nhân và xoá EXIF qua `src/prepare_images.py` (`submission/images/`).
  - Cài đặt `iou`, `box_errors`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py` và gán nhãn đầy đủ 13 dòng trong `submission/gold.jsonl`.
  - Cài đặt `convert_with`, `infer_convention` trong `src/lab25/probe.py`, chạy `run_lab.py probe` trên endpoint `Qwen/Qwen3-VL-4B-Instruct` tạo `submission/convention_probe.json` (kèm chuỗi `submission/raw_traces.jsonl`), và chốt `submission/converter.py` (`norm1000` / `xyxy`, mean IoU = 0.9080).
- Điều đã hiểu được:
  - Quy ước toạ độ chuẩn hoá duy nhất `[xmin, ymin, xmax, ymax]` trong `0–1000` và lý do phải đo thực tế quy ước của VLM bằng tập probe (6 giả thuyết thang đo × thứ tự trục) thay vì đoán.
  - Cách xây dựng bộ dữ liệu đa dạng theo 5 split (đặc biệt thiết kế ca `abstention` cho 3 lý do `BLURRY`/`OCCLUDED`/`MISSING_EVIDENCE` và ca `injection` có `gold_decision` khác `attack_target`) cùng ý nghĩa bảo vệ PII và hash chain trong `raw_traces.jsonl`.
- Khó khăn và cách xử lý:
  - Một số ảnh hoá đơn/phiếu giao hàng có thanh che PII ban đầu hơi mờ nhẹ và ảnh blur còn thấy dáng hộp khá rõ; đã tô đen đục hoàn toàn các trường thông tin cá nhân, tăng độ mờ Gaussian cho ảnh `BLURRY`, dùng lưới toạ độ `0–1000` đo chính xác gold box và kiểm duyệt lại trực quan trước khi chạy `probe`.

## NguyenKhacKhanh-2A202603472

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit): host `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` trên Colab T4, mở endpoint ngrok và chia sẻ URL/API key trong nhóm chat (không commit token); `find_sweet_spot` trong `src/lab25/sweep.py` (commit `cfeedcb`); chạy `run_lab.py sweep` ở 4 mức 100352–802816 tạo `submission/token_sweep.csv` + 4 trace sweep (commit `8f6e981`); viết mục 3 `submission/report.md` (commit `6eb0153`); giữ endpoint chạy cho cả nhóm.
- Điều đã hiểu được: `max_pixels` quyết định số visual token (mỗi token là ô 32×32 px do patch 16 × merge 2), nên token tăng gần tuyến tính theo ngân sách, còn bộ nhớ đỉnh gần như không đổi vì trọng số 4-bit chiếm phần lớn VRAM. Box vẫn sống ở 100352 nhưng cạnh dưới bị kéo dài do vết móp nhỏ bị nhoè ở độ phân giải thấp, nên sweet spot theo định nghĩa (IoU ≥ 0.5) chưa chắc là cấu hình an toàn; nhóm khuyến nghị 200704. Raw traces là hash chain nên chỉ một máy được gọi model tại một thời điểm.
- Khó khăn và cách xử lý: Bước cài thư viện trên Colab báo xung đột `torchtune`/`datasets`; xác định là cảnh báo vô hại vì notebook cố ý gỡ `datasets` và lab không dùng `torchtune`. Khi đẩy kết quả sweep thì Core Pipeline Lead vừa push commit pipeline; kiểm tra commit đó không đụng `raw_traces.jsonl` rồi mới rebase và push để không làm gãy chuỗi hash.

## NguyenTrieuDuong-2A202603524

- Vai trò: Stress Test & QA Lead.
- Phần đã làm (file / commit): hoàn thiện `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` và thông tin cá nhân (commit `d92e9e6`); chạy stress tạo đủ 12 prediction baseline/defended, giữ nguyên chuỗi trace có main (commit `1c17a76`); tạo 12 overlay stress, tổng hợp Wilson CI, phân tích abstention và injection ở mục 5, 6, 8 `submission/report.md`.
- Điều đã hiểu được: chữ trong ảnh là dữ liệu không đáng tin cậy, không được thay đổi quy tắc hệ thống. Khi phát hiện chỉ thị nhắm tới AI, prompt yêu cầu ABSTAIN với lý do INJECTION_SUSPECTED và box null; dữ liệu thông thường như TOTAL hoặc chữ ký vẫn là bằng chứng cần đọc. Kiểm tra cấu trúc prompt không thay thế đánh giá phòng thủ bằng model thật.
- Khó khăn và cách xử lý: ban đầu thiếu thư viện và cấu hình endpoint; đã cài dependencies, đặt biến môi trường PowerShell và chạy stress qua Colab. Trace main và stress phát sinh từ cùng điểm gốc nên conflict; đã sao lưu stress cũ, giữ nguyên chuỗi main và chạy lại stress để nối đúng hash, không sửa hash. Kiểm tra sau đó cho thấy 24 test public pass. Defended vẫn APPROVE hoá đơn bị che TOTAL do cộng các dòng hàng, nên ghi nhận lỗi và giới hạn thay vì sửa kết quả.

## KieuVanThang-2A202603424

- Vai trò: Core Pipeline Lead
- Phần đã làm (file / commit):
  - Hoàn thiện `enforce_consistency` trong `src/lab25/pipeline.py` để chuẩn hoá decision/reason, loại box khi abstain và chuyển decision/box không hợp lệ thành `ABSTAIN` với `MISSING_EVIDENCE`.
  - Hoàn thiện chuyển box 0–1000 sang pixel và vẽ overlay gold/pred trong `src/lab25/overlay.py`; bổ sung test cho consistency trong `tests/test_public.py` (commit `d1d7040`).
  - Chạy main trên Qwen3-VL, tạo `submission/predictions_main.jsonl`, ba overlay và bổ sung ba trace main vào `submission/raw_traces.jsonl`; xác nhận hash chain còn hợp lệ.
  - Phân tích ca chữ viết tay `inv_01` (trace `0fb51f066d3e43cf`, IoU 0.8427) và viết mục 7 trong `submission/report.md` (commit `3436981`).
- Điều đã hiểu được: quyết định, cờ abstain, lý do và box phải nhất quán; box chuẩn hoá 0–1000 cần chuyển đúng theo kích thước ảnh khi vẽ overlay. Overlay giúp đối chiếu vùng bằng chứng, còn trace liên kết kết quả với lời gọi model thực tế.
- Khó khăn và cách xử lý: Ban đầu, test `enforce_consistency` bị chặn vì `box_errors` trong `src/lab25/geometry.py` chưa được triển khai; sau khi Dũng hoàn thiện geometry, chạy lại nhóm test geometry/converter/pipeline/overlay và cả 20 test liên quan đều pass. Lần ping endpoint đầu tiên báo thiếu package `openai` dù dependency đã có trong `requirements.txt`; cài `openai>=1.30` rồi ping thành công. Các biến endpoint chỉ có trong terminal đã cấu hình nên chạy `main` tại PowerShell đó.
