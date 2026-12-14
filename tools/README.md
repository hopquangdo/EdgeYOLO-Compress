# tools/

Công cụ dòng lệnh dùng chung cho mọi dự án, không gắn với dataset nào: dataset truyền vào qua `--data`. Các thư mục xếp theo thứ tự các bước của chuỗi: search, compress, quantize, eval, deploy. Thuật toán SHO và hàm mục tiêu nằm trong package `ultralytics/engine/sho/`. Mọi script đều chạy từ thư mục gốc repo, ví dụ `python tools/compress/prune.py ...`.

| Thư mục | Tệp | Vai trò |
|---|---|---|
| `search/` | `search.py`, `experiment.py` | tìm siêu tham số bằng SHO và chạy thí nghiệm SHO |
| `compress/` | `train_sparsity.py` | huấn luyện thưa hóa với phạt L1 lên $\gamma$ của BatchNorm |
| | `prune.py`, `check_prune.py` | cắt kênh theo ngưỡng toàn cục và kiểm tra mô hình đã cắt |
| | `finetune.py` | tinh chỉnh sau cắt (nhánh B) |
| | `distill.py` | chưng cất bản B (CrossKD + PKD + trọng số đồng thuận hai nhánh), teacher YOLO26s-SHO; gọi qua `projects/ppe/run/run_distill.py` |
| `quantize/` | `ptq.py` | lượng tử hóa sau huấn luyện INT8 |
| | `qat.py`, `tie_qat_scales.py`, `export_qat_onnx.py` | QAT INT8, đồng bộ thang lượng tử, xuất ONNX có Q/DQ |
| `eval/` | `eval_sets.py` | đánh giá trên 6 tập (all, baseline, client1 đến client4), val và test. Mô hình QAT/PTQ phải thêm `--no-fuse` |
| `deploy/` | `export_onnx.py` | xuất ONNX cho mô hình không QAT (baseline YOLO26n); mô hình QAT dùng `quantize/tie_qat_scales.py` |
| | `build_engine.py` (`--all` cho cả bộ engine của báo cáo) | ONNX thành engine TensorRT bằng `trtexec`: 960, batch động 1–16 (tối ưu ở 8), INT8 (Q/DQ) hoặc FP16; build tại nơi chạy engine |
| | `bench_engine.py`, `edge_emu.py` | đo độ trễ GPU (median, p95, p99), FPS theo batch; `edge_emu.py` giới hạn GPU như Jetson Orin Nano (nền tảng mô phỏng) |
| | `eval_engine.py` | mAP của engine trên tập test gộp, kiểm tra build engine không tụt độ chính xác |
| | `deepstream/` | `config_infer.txt`, `labels.txt`, `ds_bench.py`, `bench_pipeline.py`: đo FPS toàn hệ thống trên pipeline DeepStream |

Script chạy server, vẽ hình và phân tích lỗi của từng dự án nằm trong `projects/<tên>/`, ví dụ `projects/ppe/run/` và `projects/ppe/report/`.
