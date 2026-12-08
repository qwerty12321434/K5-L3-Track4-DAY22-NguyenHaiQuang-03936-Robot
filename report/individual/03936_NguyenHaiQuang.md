# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên **Nguyễn Hải Quang** · MSSV **03936** · Ngày **08/12/2026**

Tất cả 17 test đã qua. Số liệu lấy từ `src/robot/results.json`, các CSV trong `src/robot/results/` và lượt chấm riêng cấu hình LiDAR trong `src/robot/results/ground_choice.json`.

## 1. Depth và median scaling

| Predictor `noisy`, seed 0 | AbsRel | RMSE (m) | δ1 | Scale |
|---|---:|---:|---:|---:|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Trên 69.870 pixel GT hợp lệ, chiếu ngược sang 3D rồi chiếu lại ảnh cho sai số depth tối đa 0.0000 m. Với predictor `noisy`, median scaling nhân dự đoán với tỉ số trung vị GT trên trung vị dự đoán để giảm sai lệch thang đo. Hệ số 1.2671 bù cho việc predictor thường dự đoán depth thấp hơn GT. AbsRel giảm từ 0.2000 xuống 0.0419. Phép căn này cần GT, nên độ chính xác sau căn chỉ mô tả trường hợp có dữ liệu tham chiếu. Khi triển khai, nếu thiếu tham chiếu, hàng `none` phản ánh đầu ra trực tiếp.

Sau căn least squares (`xyz_after_lsq`), sai số 3D trung vị của `noisy` là 0.1503 m và p95 là 0.6909 m. Khoảng 95% điểm được chấm có sai số không quá 0.6909 m.

## 2. Mô hình tương đối và điểm thưa

| Predictor `relative`, seed 0 | AbsRel | δ1 |
|---|---:|---:|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

Đầu ra tương đối gần dạng `a / depth + b`. Căn trong không gian nghịch đảo cho phép tìm cả hệ số nhân và độ dời trước khi lấy nghịch đảo để thu lại depth. Khi đã lấy nghịch đảo, độ dời trong disparity biến thành sai lệch phi tuyến theo depth, nên nhân median hoặc fit tuyến tính trong depth chỉ bù được một phần. Với mô hình metric, nên đo đầu ra theo mét trước khi căn. Có thể dùng hệ số nhân nếu dữ liệu tham chiếu cho thấy chủ yếu có lệch thang đo và báo riêng số sau căn.

**2b. Căn chỉnh predictor `relative` bằng điểm LiDAR thưa, seed 0–4**

| Điểm dùng để căn | % pixel ảnh | AbsRel | XYZ p95 (m) |
|---|---:|---:|---:|
| GT dày | 90.98 | 0.0397 | 0.6929 |
| Mỗi 6 hàng | 7.54 | 0.0397 | 0.6933 |
| Mỗi 12 hàng | 3.76 | 0.0398 | 0.6946 |
| Mỗi 24 hàng | 1.88 | 0.0399 | 0.6944 |

Mức 1.88% là mức thấp nhất đã thử. So với GT dày, AbsRel tăng khoảng 0.0001 và XYZ p95 tăng khoảng 0.0016 m theo số chưa làm tròn. Mức này chấp nhận được trong mô phỏng vì các điểm căn vẫn phân bố qua nhiều vùng ảnh. Với LiDAR thật, điểm có thể tập trung ở vài khoảng cách hoặc thiếu ở các mép vật. Sai lệch hiệu chuẩn và nhiễu có tương quan cũng có thể làm phép fit kém ổn định.

## 3. Ngưỡng mặt đường

Số liệu trên seed tuning 0–4, cố định `eps = 0.4 m`. Các cột là tỉ lệ trên thang 0–1.

| Threshold (m) | ground_recall | object_points_lost | low_obstacle_points_lost |
|---:|---:|---:|---:|
| 0.10 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.20 | 0.9957 | 0.0759 | 0.5866 |
| 0.30 | 0.9999 | 0.1291 | 0.9798 |

Tăng ngưỡng làm nhiều điểm gần mặt phẳng RANSAC được coi là mặt đường. Từ 0.10 lên 0.30 m, ground recall tăng khoảng 3.3 điểm phần trăm nhưng tỉ lệ mất điểm vật thấp tăng khoảng 75.1 điểm phần trăm. Với yêu cầu ưu tiên giữ vật thấp, chọn 0.10 m trong lưới đã quét. Cấu hình này vẫn loại nhầm khoảng 22.9% điểm vật thấp trên tuning và để sót khoảng 3.3% điểm mặt đường.

## 4. DBSCAN và box

Trên seed 5–9, cấu hình mặc định tạo trung bình 38.2 hộp mỗi khung, so với 9.2 hộp nhãn, và có 154 FP trong 5 khung. Điểm mặt đường còn sót, cột và tường có thể tạo cụm dù không có hộp nhãn tương ứng. Một vật có thể bị tách thành nhiều cụm nếu khoảng cách giữa các nhóm điểm lớn hơn `eps` hoặc điểm ở giữa quá thưa. Ngược lại, `eps` lớn có thể nối hai vật qua chuỗi điểm đủ dày. Cả hai trường hợp đều làm hộp bao sai, khiến IoU giảm hoặc sinh hộp dư.

Vật xa thường có khoảng cách giữa các điểm quét lớn hơn. Có thể dùng `eps` nhỏ ở gần và tăng có giới hạn theo khoảng cách để giữ cụm ở xa, rồi đo lại trên dữ liệu giữ lại vì tăng quá mức sẽ dễ gộp hai vật. Sweep của bài dùng `eps` cố định.

## 5. Stereo và ảnh thật

| SGBM (chọn trên seed 0–4) | numDisparities | blockSize | Độ phủ | AbsRel | XYZ p95 (m) |
|---|---:|---:|---:|---:|---:|
| Seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| Seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

Cấu hình 32/7 có XYZ p95 thấp nhất trên seed tuning trong các cặp có độ phủ từ 0.8. Trên ảnh màu phẳng, nhiều khối ảnh ở các vị trí khác nhau trông giống nhau. SGBM khó xác định disparity, nên có ít pixel depth hợp lệ hơn và sai số 3D tăng mạnh ở những điểm vẫn được chấm.

TUM RGB-D `freiburg1_xyz` gồm 8 khung mẫu ở độ phân giải 240 × 320. Các ô dưới đây ghi RMSE depth / XYZ p95, đều theo mét.

| TUM | 1% | 5% | 10% |
|---|---:|---:|---:|
| nearest | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

`linear` cho RMSE thấp hơn vì làm mượt tốt trong vùng có độ sâu thay đổi liên tục. Tại mép vật, phép nội suy có thể trộn tiền cảnh với hậu cảnh và tạo điểm 3D ở giữa hai bề mặt. `nearest` có thể tạo vùng bậc thang nhưng giữ giá trị của điểm đo gần nhất. Khi quan tâm đến sai số không gian lớn gần vật cản, ưu tiên XYZ p95 để so hai cách nội suy, đồng thời xem độ phủ và kiểm tra trực tiếp các vùng mép vật.

## 6. Đề xuất và rủi ro

| Thiết lập LiDAR, chấm trên seed 5–9 | threshold (m) | eps (m) | P | R | F1 | Low lost |
|---|---:|---:|---:|---:|---:|---:|
| Mặc định | 0.15 | 0.60 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| Ưu tiên giữ điểm vật thấp, chọn trên seed 0–4 | 0.10 | 0.40 | 0.1648 | 0.6304 | 0.2613 | 0.2734 |
| F1 cao nhất trên seed 0–4 | 0.30 | 0.80 | 0.4933 | 0.8043 | 0.6116 | 0.9237 |

Đề xuất **threshold = 0.10 m, eps = 0.40 m** nếu mục tiêu là ưu tiên giữ các điểm của vật thấp để xử lý tránh vật cản. Trên tuning, chọn ngưỡng có tỉ lệ mất điểm vật thấp thấp nhất (0.2286), rồi chọn `eps` có F1 cao nhất trong ba cặp cùng ngưỡng. F1 của ba cặp lần lượt là 0.2308, 0.1203 và 0.1385 ứng với `eps` 0.40, 0.60 và 0.80 m. Cặp tối ưu F1 toàn lưới đạt 0.5045 trên tuning, nhưng loại tới 0.9798 số điểm vật thấp trên cùng tập đó. Nhãn dùng để chấm hộp không bao gồm vật thấp, nên F1 hộp có thể tăng dù khả năng giữ điểm vật thấp giảm.

Lượt chấm riêng trong `ground_choice.json` cho thấy cấu hình đề xuất giảm tỉ lệ mất điểm vật thấp từ 45.5% xuống 27.3% so với mặc định, đổi lại F1 và recall hộp đều giảm. Giữ được một phần điểm vật thấp chỉ là điều kiện đầu vào cho bước phát hiện hoặc tránh vật. Trên đường thật có độ dốc thay đổi, một mặt phẳng RANSAC có thể không mô tả đủ bề mặt. Điều đó có thể làm sót điểm mặt đường hoặc vẫn loại nhầm điểm ở sát mặt đất.

## Bonus (nếu làm)

### Depth Anything V2 trên MuJoCo

Hai bản Small được chạy trên CPU với cùng ảnh seed 0 và 69.870 pixel GT hợp lệ. Bản Relative Small dự đoán đại lượng dạng nghịch đảo độ sâu. Bản Metric Indoor Small trả độ sâu theo mét.

| Mô hình | Cách căn | AbsRel | RMSE depth (m) | δ1 |
|---|---|---:|---:|---:|
| Relative Small | none | 1.0686 | 13.0523 | 0.0417 |
| Relative Small | median | 2.3095 | 34.4778 | 0.2754 |
| Relative Small | lsq_depth | 0.7322 | 2.7266 | 0.2227 |
| Relative Small | lsq_disparity | 0.0661 | 0.4375 | 0.9979 |
| Metric Indoor Small | none | 0.2487 | 1.0610 | 0.4349 |
| Metric Indoor Small | median | 0.1267 | 1.1109 | 0.7058 |
| Metric Indoor Small | lsq_depth | 0.1394 | 0.6601 | 0.8834 |
| Metric Indoor Small | lsq_disparity | 0.1625 | 1.2784 | 0.6777 |

Với Relative Small, căn cả hệ số nhân và độ dời trong disparity cho AbsRel thấp nhất (0.0661), so với 0.0397 của predictor `relative` giả lập khi dùng cùng cách căn. Median scaling sau phép nghịch đảo làm AbsRel và RMSE tăng dù δ1 tăng. Một cơ chế có thể giải thích kết quả là disparity gần 0 trở thành depth rất lớn khi lấy nghịch đảo, sau đó bị khuếch đại bởi hệ số median 5.4278. Phép căn `lsq_disparity` xử lý độ dời trước khi lấy nghịch đảo.

Với Metric Indoor Small, hàng `none` đo đầu ra trực tiếp theo mét. So với predictor `noisy` giả lập ở hàng `none`, mô hình có AbsRel cao hơn (0.2487 so với 0.2000) nhưng RMSE thấp hơn (1.0610 m so với 1.1610 m). Median scaling cho AbsRel thấp nhất của bản metric, còn `lsq_depth` cho RMSE thấp nhất. Các hàng căn chỉnh đều sử dụng GT. Predictor giả lập được tạo từ GT theo dạng sai lệch đã biết. Cảnh MuJoCo màu phẳng và chỉ có một seed trong lượt bonus này, nên các kết quả mô tả cảnh thử nghiệm cụ thể.

### Depth Anything V2 Relative trên TUM RGB-D

Dùng 8 khung `freiburg1_xyz` ở độ phân giải 240 × 320. Ở mỗi mật độ, căn scale/shift của mô hình trên các pixel depth thưa trong không gian disparity, rồi chấm cả ba phương pháp trên các pixel hợp lệ chưa được dùng làm đầu vào. Mỗi ô ghi **RMSE depth / XYZ p95**, tính bằng mét.

| Phương pháp | 1% điểm đầu vào | 5% điểm đầu vào | 10% điểm đầu vào |
|---|---:|---:|---:|
| nearest | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |
| hf_sparse_aligned | 0.1328 / 0.2806 | 0.1336 / 0.2824 | 0.1346 / 0.2867 |

Ở mật độ 1%, mô hình giảm RMSE so với `nearest` (0.1328 m so với 0.1455 m), trong khi `linear` đạt RMSE thấp nhất (0.1268 m). XYZ p95 của mô hình cao hơn cả hai phép nội suy ở mọi mật độ. Từ 1% lên 10%, sai số của hai phương pháp nội suy giảm rõ, còn RMSE và XYZ p95 của mô hình gần như giữ nguyên. Điểm depth bổ sung giúp ước lượng phép căn toàn ảnh nhưng phép biến đổi chỉ có hai tham số, nên các sai lệch cục bộ trong dự đoán vẫn còn. Nếu ưu tiên XYZ p95 trên 8 khung này, `nearest` cho kết quả tốt nhất ở cả ba mức.

Nguồn số liệu: `src/robot/results/depth_hf.json`, `src/robot/results/depth_hf_metric.json`, `src/robot/results/tum_hf.csv` và `src/robot/results/tum_hf.json`.

## Dùng AI

Dùng AI để giải thích và gợi ý kiểm thử từng TODO soạn bản nháp báo cáo từ các tệp kết quả. Phần triển khai TODO và lượt chạy chính do học viên thực hiện. AI hỗ trợ chạy thêm cấu hình đã chọn trên seed 5–9 để ghi `ground_choice.json`.
