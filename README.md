# Ứng dụng Toán cao cấp 2 và Toán cao cấp 3 trong mạng nơ-ron thông tin vật lý (PINN)

Mã nguồn thực nghiệm cho bài báo:

> Phạm Kim Thủy (2026). Ứng dụng học phần Toán cao cấp 2 và Toán cao cấp 3 (Trường Đại học Tài nguyên và Môi trường Thành phố Hồ Chí Minh) trong mạng nơ-ron thông tin vật lý. *VJE Tạp chí Giáo dục* (bản thảo gửi đăng).

Tác giả: Phạm Kim Thủy – Bộ môn Toán ứng dụng, Khoa Khoa học ứng dụng, Trường Đại học Tài nguyên và Môi trường Thành phố Hồ Chí Minh. ORCID: [0009-0005-4993-0748](https://orcid.org/0009-0005-4993-0748)

## Nội dung

| Tên ví dụ (`--only`) | Bài toán | Phương pháp so sánh |
|---|---|---|
| `newton`  | Bài toán 1 – Làm nguội Newton: dT/dt = −k(T − T_a) | Runge–Kutta bậc 4 |
| `osc`     | Bài toán 2a – Dao động tắt dần (bài toán thuận): m x″ + c x′ + k_s x = 0 | Runge–Kutta bậc 4 |
| `inverse` | Bài toán 2b – Bài toán ngược: xác định hệ số cản c từ 40 điểm đo có nhiễu 1% | Giá trị đúng c = 0,4 |
| `heat`    | Bài toán 3 – Phương trình truyền nhiệt 1D: u_t = D u_xx | Sơ đồ sai phân hiện FTCS |
| `relu`    | Bài toán 2a với hàm kích hoạt ReLU thay cho tanh | – |
| `report`  | Đọc kết quả đã lưu, in Bảng 3–5 và vẽ Hình 1–4 | – |

## Yêu cầu

Python ≥ 3.10, PyTorch, NumPy, Matplotlib. Kết quả trong bài báo được chạy trên CPU của Google Colab (Python 3.13, PyTorch 2.14), số thực độ chính xác kép, hạt giống 0.

## Cách chạy trên Google Colab

Dán toàn bộ `pinn_tcc23.py` vào một ô, chạy ô đó, rồi chạy lần lượt từng lệnh sau (mỗi ví dụ được lưu ngay vào `results/<tên>.pkl`):

```python
main(["--only", "newton"])                                        # Bài toán 1
main(["--only", "osc",     "--adam2", "20000", "--lbfgs", "1000"])  # Bài toán 2a
main(["--only", "inverse", "--adam2", "20000", "--lbfgs", "1000"])  # Bài toán 2b
main(["--only", "heat"])                                          # Bài toán 3
main(["--only", "relu",    "--adam2", "20000", "--lbfgs", "1000"])  # So sánh ReLU
main(["--only", "report"])                                        # Bảng 3–5 và Hình 1–4
```

Chạy từ dòng lệnh: `python pinn_tcc23.py --only heat`. Chạy thử nhanh: `--quick`.

## Kết quả chính (sai số L² tương đối)

| Bài toán | PINN | Phương pháp truyền thống |
|---|---|---|
| 1. Làm nguội Newton | 2,4×10⁻⁵ | RK4: 4,5×10⁻⁵ |
| 2a. Dao động tắt dần | 1,8×10⁻³ | RK4: 4,0×10⁻⁴ |
| 2b. Bài toán ngược | c = 0,396 (sai số 1,0%) | – |
| 3. Truyền nhiệt 1D | 3,7×10⁻⁴ | FTCS: 3,3×10⁻³ |

## Giấy phép

MIT License – xem tệp `LICENSE`.
