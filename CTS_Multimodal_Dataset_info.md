# TỪ ĐIỂN VÀ MÔ TẢ TẬP DỮ LIỆU (`CTS_Multimodal_Dataset_5000.csv`)

### 1. Thông tin tổng quan
* **Tên tệp:** `CTS_Multimodal_Dataset_5000.csv`
* **Quy mô:** **5.000 bản ghi** × **59 thuộc tính**.
* **Đơn vị quan sát:** Mỗi dòng tương ứng với **1 bàn tay** được thăm khám, thuộc về **3.400 bệnh nhân** (`PT_0001` đến `PT_3400`). Một bệnh nhân có thể có 1 hoặc 2 bản ghi (tay Trái và/hoặc tay Phải).
* **Cấu trúc thuộc tính:** Chia thành 6 nhóm từ Phần A đến Phần F theo quy trình thăm khám lâm sàng và cận lâm sàng.

---

### 2. Chi tiết các nhóm biến

#### Phần A: Thông tin hành chính, nhân trắc và bệnh nền (10 cột)
| Tên cột | Kiểu dữ liệu | Miền giá trị / Đơn vị | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `Patient_ID` | Chuỗi | `PT_0001` – `PT_3400` | Mã định danh duy nhất của từng bệnh nhân |
| `Hand_Side` | Phân loại | `Phai`, `Trai` | Bên bàn tay được thăm khám |
| `Age` | Số nguyên | Tuổi | Tuổi của bệnh nhân ($\ge 18$) |
| `Gender` | Phân loại | `Nam`, `Nu` | Giới tính |
| `BMI` | Số thực | $\text{kg/m}^2$ | Chỉ số khối cơ thể |
| `Dominant_Hand` | Phân loại | `Phai`, `Trai` | Tay thuận của bệnh nhân |
| `Occupation` | Phân loại | `Van phong`, `Lao dong thu cong`, `Noi tro`, `Cong nhan may`, `Khac` | Nhóm nghề nghiệp chính |
| `Diabetes` | Nhị phân | `0`, `1` | Tiền sử bệnh đái tháo đường (`1`: Có, `0`: Không) |
| `Hypothyroidism` | Nhị phân | `0`, `1` | Tiền sử bệnh suy giáp (`1`: Có, `0`: Không) |
| `Rheumatoid_Arthritis` | Nhị phân | `0`, `1` | Tiền sử viêm khớp dạng thấp (`1`: Có, `0`: Không) |

---

#### Phần B: Bộ câu hỏi sàng lọc Kamath-Stothard – KSQ (9 cột)
* Gồm 9 cột: `KSQ_1`, `KSQ_2`, `KSQ_3`, `KSQ_4`, `KSQ_5`, `KSQ_6`, `KSQ_7`, `KSQ_8`, `KSQ_9`.
* **Miền giá trị:** Nhị phân (`1`: Có, `0`: Không).
* **Lưu ý nghiệp vụ:** Cột `KSQ_8` (triệu chứng liên quan đến thai kỳ/nội tiết nữ) không áp dụng cho bệnh nhân nam nên nhận giá trị khuyết (`NaN`) khi `Gender == 'Nam'`.

---

#### Phần C: Bộ 6 tiêu chí chẩn đoán lâm sàng – CTS-6 (6 cột)
* Đánh giá thực thể trên từng bàn tay (`1`: Dương tính, `0`: Âm tính):

| Tên cột | Trọng số chuẩn | Ý nghĩa lâm sàng |
| :--- | :---: | :--- |
| `CTS6_1_MedianParesthesia` | $3.5$ | Tê bì vùng chi phối của dây thần kinh giữa |
| `CTS6_2_NocturnalSymptoms` | $4.0$ | Triệu chứng tê/đau nặng hơn về đêm |
| `CTS6_3_ThenarAtrophyWeakness` | $5.0$ | Teo hoặc yếu cơ mô cái |
| `CTS6_4_TinelSign` | $4.0$ | Nghiệm pháp Tinel dương tính |
| `CTS6_5_PhalenTest` | $5.0$ | Nghiệm pháp Phalen dương tính |
| `CTS6_6_TwoPointDiscrimination` | $4.5$ | Giảm khả năng phân biệt hai điểm ($> 5\text{ mm}$) |

---

#### Phần D: Bộ câu hỏi đánh giá Boston – BCTQ (19 cột)
* **Thang mức độ triệu chứng – SSS (11 cột):** `SSS_1` $\rightarrow$ `SSS_11` (Symptom Severity Scale).
* **Thang mức độ suy giảm chức năng – FSS (8 cột):** `FSS_1` $\rightarrow$ `FSS_8` (Functional Status Scale).
* **Miền giá trị:** Thang điểm nguyên từ `1` (không triệu chứng/không khó khăn) đến `5` (rất nặng/không thể thực hiện).

---

#### Phần E: Thông số điện sinh lý thần kinh – NCS/EMG (13 cột)
| Tên cột | Kiểu dữ liệu | Miền giá trị / Đơn vị | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `NCS_Performed` | Nhị phân | `0`, `1` | Trạng thái thực hiện đo điện cơ (`1`: Có đo, `0`: Không đo) |
| `NCS_Status` | Phân loại | `Observed`, `Not_Measured`, `Physiological_Absence` | Trạng thái kết quả đo:<br>• `Observed`: Đo hợp lệ, có ghi nhận sóng<br>• `Not_Measured`: Chưa thực hiện đo<br>• `Physiological_Absence`: Đo hợp lệ nhưng mất đáp ứng sóng sinh lý |
| `SNAP_Absent_Flag` | Nhị phân | `0`, `1` | Cờ đánh dấu mất sóng cảm giác (SNAP) |
| `CMAP_Absent_Flag` | Nhị phân | `0`, `1` | Cờ đánh dấu mất sóng vận động (CMAP) |
| `Median_DSL_ms` | Số thực | $\text{ms}$ | Tiềm thời cảm giác đoạn xa – Dây thần kinh Giữa |
| `Median_SNAP_uV` | Số thực | $\mu\text{V}$ | Biên độ điện thế hoạt động cảm giác – Dây thần kinh Giữa |
| `Median_SCV_ms` | Số thực | $\text{m/s}$ | Tốc độ dẫn truyền cảm giác – Dây thần kinh Giữa |
| `Median_DML_ms` | Số thực | $\text{ms}$ | Tiềm thời vận động đoạn xa – Dây thần kinh Giữa |
| `Median_CMAP_mV` | Số thực | $\text{mV}$ | Biên độ điện thế hoạt động cơ – Dây thần kinh Giữa |
| `Ulnar_DSL_ms` | Số thực | $\text{ms}$ | Tiềm thời cảm giác đoạn xa – Dây thần kinh Trụ (đối chiếu) |
| `Ulnar_SNAP_uV` | Số thực | $\mu\text{V}$ | Biên độ cảm giác – Dây thần kinh Trụ (đối chiếu) |
| `Ulnar_DML_ms` | Số thực | $\text{ms}$ | Tiềm thời vận động đoạn xa – Dây thần kinh Trụ (đối chiếu) |
| `Ulnar_CMAP_mV` | Số thực | $\text{mV}$ | Biên độ vận động – Dây thần kinh Trụ (đối chiếu) |

---

#### Phần F: Biến mục tiêu / Nhãn phân lớp (2 cột)
| Tên cột | Kiểu dữ liệu | Miền giá trị | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `Y_NCS` | Số nguyên | `0`, `1`, `2`, `3` hoặc `NaN` | Phân độ mức độ nặng thuần túy theo điện sinh lý (`NaN` nếu chưa đo NCS) |
| `Y_Final` | Số nguyên | `0`, `1`, `2`, `3` | **Nhãn mục tiêu chính** – Kết luận phân tầng cuối cùng của bác sĩ:<br>• `0`: Không mắc CTS<br>• `1`: Mức độ Nhẹ<br>• `2`: Mức độ Trung bình<br>• `3`: Mức độ Nặng |