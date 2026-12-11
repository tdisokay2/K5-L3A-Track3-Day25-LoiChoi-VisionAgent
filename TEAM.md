# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** LoiChoi
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/tdisokay2/K5-L3A-Track3-Day25-LoiChoi-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | TODO | TODO | Infra & Sweep Lead | TODO |
| 2 | Hồ Văn Dũng | 2A202603458 | Data & Probe Lead | Chuẩn bị & che PII 13 ảnh BYOD (`submission/images/`), gán nhãn `gold.jsonl`, hoàn thiện `src/lab25/geometry.py`, `src/lab25/probe.py`, chạy probe tạo `convention_probe.json` và hoàn thiện `submission/converter.py` |
| 3 | TODO | TODO | Core Pipeline Lead | TODO |
| 4 | TODO | TODO | Stress Test & QA Lead | TODO |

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

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:
