# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: [điền tên, 1–3 người] · Máy: [điền chip, RAM, GPU nếu có] · Engine + phiên bản: [điền, ví dụ llama.cpp b12977]
Model: [điền, ví dụ Qwen3-8B] · Ngày đo: [điền]

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | Ngưỡng mặc định của lab |

## 1 · KV calculator

Với full attention, mỗi token lưu một vector K và một vector V cho mỗi KV head ở mỗi layer. Từ các trường `num_hidden_layers`, `num_key_value_heads` và `head_dim` trong config, tính `byte/token = 2 × số layer × số KV head × head_dim × byte/phần tử`. Cache `f16` dùng 2 byte/phần tử. Cache `q8_0` dùng 34 byte mỗi khối 32 phần tử, gồm 32 giá trị int8 và 2 byte lưu hệ số scale.

| Config | Số layer | Số KV head | `head_dim` | `f16` (byte/token) | `f16` tại 4096 token (MiB) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114 688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114 688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147 456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147 456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163 840 | 640 |

Đối chiếu với `Qwen3-8B-Q4_K_M.gguf` trên Windows 11 bằng llama.cpp build 13043, dùng `-c 4096 -np 1 -v`. Lấy số từ lượt cấp phát cuối trong log. Dòng `KV buffer size = 0.00 MiB` thuộc lượt thử `fit`.

| Kiểu cache K và V | Byte/token | Tính ở 4096 token (MiB) | `llama-server` (MiB) | Sai lệch |
|---|---:|---:|---:|---:|
| `f16` | 147 456 | 576,00 | 576,00 | 0,00% |
| `q8_0` | 78 336 | 306,00 | 306,00 | 0,00% |

Cả hai phép đo đều đạt ngưỡng sai lệch ≤ 2%. Server báo đúng 4096 ô KV cho 36 layer và dùng đúng kiểu cache đã yêu cầu. Tổng dung lượng tính bằng `byte/token × 4096 / 2**20` khớp với log ở độ chính xác hiển thị. [Kết quả đo](../results/kv.json)

Hàm báo `ValueError` khi config mô tả kiến trúc hybrid có lớp `linear_attention` hoặc MLA có trường `kv_lora_rank`. Hybrid có phần trạng thái truy hồi riêng, còn MLA lưu biểu diễn nén, nên công thức K và V đầy đủ ở trên không áp dụng cho hai trường hợp này.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo.** A (`reuse 0`) sẽ có `cache_n` trung vị cao hơn và TTFT trung vị thấp hơn B (`reuse 0`). Ở A, khối system prompt và danh sách công cụ nằm ở đầu và giữ nguyên giữa các lượt, nên server có thể dùng lại phần lớn tiền tố. Ở B, giờ thay đổi ngay đầu prompt, nên tiền tố chung ngắn và server phải tính lại nhiều token hơn. Tôi dự đoán B (`reuse 256`) sẽ có `cache_n` và TTFT gần với B (`reuse 0`), vì prompt mới vẫn chứa đoạn giờ đã đổi ở đầu.

Đo với `Qwen3-8B-Q4_K_M.gguf` trên llama.cpp build 13043, context 8192 và một slot (`-np 1`). Mỗi biến thể có 20 lượt đo sau một lượt làm nóng. [Dữ liệu từng lượt](../results/prompt_order.json)

| Biến thể | TTFT trung vị (s) | `cache_n` trung vị (token) | `prompt_n` trung vị (token) |
|---|---:|---:|---:|
| A (`reuse 0`) | 0,362 | 2 990 | 42,5 |
| B (`reuse 0`) | 13,977 | 14 | 3 018,5 |
| B (`reuse 256`) | 14,691 | 14 | 3 018,5 |

Kết quả phù hợp với dự đoán về tái sử dụng cache. Ở A, phần đầu cố định giúp lấy lại khoảng 2 990 token từ cache. Khi đưa giờ lên đầu ở B, tiền tố chung rút xuống còn 14 token theo trung vị, khiến server phải xử lý lại khoảng 3 019 token. TTFT trung vị của B (`reuse 0`) cao gấp khoảng 38,6 lần A.

Bật `reuse 256` ở B cho cùng trung vị `cache_n` và `prompt_n`, phù hợp với việc đoạn giờ mới ở đầu prompt vẫn làm đứt tiền tố chung. TTFT trung vị đo được tăng 0,715 s, khoảng 5,1%. Cần đo lặp để xác định mức tăng này có lặp lại hay không.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate


Ngưỡng đã ghi trong `submission/gate.json` trước khi đo gồm mean KLD ≤ 0,05, same-top ≥ 90% và mức giảm điểm tiếng Việt ≤ 5 điểm phần trăm. Các ngưỡng này nhằm giữ phân phối dự đoán gần bản BF16, giữ cùng token xác suất cao nhất ở ít nhất 90% vị trí và chấp nhận giảm tối đa một câu đúng trên 30 task tiếng Việt so với bản tham chiếu.

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO trước khi đo.** Dùng ngưỡng mặc định của lab cho mọi mức tải và số slot. TTFT p95 phải ≤ 2 s và ITL phải ≤ 100 ms.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
