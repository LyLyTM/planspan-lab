# planspan-lab

Mô hình đồ chơi exact (mọi số là `Fraction`, thư viện chuẩn thuần) về
**chọn horizon thực thi thích ứng cho VLA**: policy chọn thực thi bao
nhiêu action từ chuỗi đề xuất trước khi lấy quan sát mới (một lần gọi
VLA). Câu hỏi của lab: khi nào một policy horizon tối ưu *chỉ theo
thành công* thắng horizon cố định tốt nhất đồng thời dùng ít lần gọi
hơn — và cơ chế nào phải tồn tại để điều đó xảy ra?

Lấy cảm hứng từ abstract của *PlanSpan: Learning Adaptive Execution
Horizons for Vision-Language-Action Models* (arXiv:2612.36206, nộp
22/12/2026). Lab này **không tái lập** PlanSpan, Horizon Wager hay số
liệu của tác giả (50 nhiệm vụ MetaWorld, thành công cao hơn
7,9–10,5% và ít lần gọi VLA hơn 71,4–74,1% so baseline thành công
nhất là khẳng định của tác giả). Mọi mô hình dưới đây do lab tự định
nghĩa tường minh để đếm được toàn bộ.

## Mô hình

Episode gồm các đoạn `(độ dài, a, b)`. Ở bước thứ `i` kể từ quan sát
gần nhất, xác suất hỏng là `a + b·(i−1)` — kế hoạch càng cũ càng rủi
ro. Thực thi một chunk `h` action tốn một lần gọi. Mỗi lần *replan*
(mỗi biên chunk trừ cuối episode) hỏng thêm với xác suất `d` — cách
lab mã hoá tường minh tổn thất phối hợp mà abstract gán cho horizon
ngắn. Cảnh chuẩn: 24 bước đồng nhất `a = 1/200, b = 1/400`; cảnh hai
pha: 16 bước ổn định (`a = 1/200, b = 1/1000`) rồi 8 bước biến động
(`a = 1/50, b = 3/100`). Policy thích ứng là DP Semi-MDP exact theo
vị trí; policy cố định replan mỗi `h` bước.

## Phát hiện chính

1. **Không có giá của replan thì không có đánh đổi.** Với `d = 0` và
   độ dốc cũ kế hoạch `b > 0`, thành công giảm đơn điệu theo `h`
   (88,67% ở `h = 1` xuống 43,70% ở `h = 24`), và DP thích ứng trên
   cảnh hai pha chọn `h = 1` ở mọi vị trí (24 lần gọi). Chỉ cần
   `d = 1%` là optimum nhảy tới `h = 3`: 77,80% với 8 lần gọi, trong
   khi `h = 1` sụp còn 70,37% vì gánh 23 lần rút rủi ro replan.
   Optimum tăng theo `d`: `h = 1, 3, 4, 5, 6, 8` tại
   `d = 0; 1; 2; 3; 5; 10%`. Khẳng định "tối ưu thành công thắng cố
   định với ít lần gọi hơn" hàm ý một cơ chế phạt replan (mất phối
   hợp, chi phí suy luận, hay dị biệt trạng thái) — không có cơ chế
   đó, horizon ngắn thắng tuyệt đối. Census 231 ô (độ dốc `b` × `d`):
   `h` tối ưu trải 1–24, không một horizon cố định nào đúng quá
   41/231 ô.
2. **Thích ứng thắng cả hai chỉ số khi pha ổn định đến trước — và
   không phải lúc nào cũng vậy.** Cảnh hai pha `d = 3%`: cố định tốt
   nhất `h = 2` đạt 49,20% với 12 lần gọi; DP chọn `(8, 8)` trong pha
   ổn định rồi `h = 1` suốt pha biến động: 56,42% với 10 lần gọi
   (+7,22 điểm, −16,7% lần gọi). Đảo thứ tự pha (biến động trước):
   DP vẫn +7,63 điểm nhưng dùng 9 lần gọi so 8 của cố định tốt nhất
   — thắng thành công, thua chi phí. Census 100 ô hai pha: DP trội
   hơn cố định tốt nhất ở cả hai chỉ số trong 62 ô, thắng thành công
   nhưng tốn lần gọi hơn trong 10 ô, bằng nhau 28 ô; lợi ích trung
   bình +4,62 điểm. Thứ tự pha là một biến của khẳng định, không
   phải chi tiết.
3. **Nhiều lần gọi hơn optimum là tự làm hại.** Thành công theo đúng
   số lần gọi trên cảnh hai pha là một cái gù: đỉnh 56,42% tại 10 lần
   gọi, còn 52,11% tại 14 lần gọi và 0,04% tại 1 lần gọi. Ngân sách
   truy vấn không phải tài nguyên đơn điệu — qua đỉnh, mỗi lần gọi
   thêm mua thông tin tươi bằng rủi ro replan và lỗ ròng. Báo cáo
   "ít lần gọi hơn" chỉ có nghĩa khi kèm vị trí so với đỉnh này.
4. **Wager nhị phân che mất horizon trung gian.** Quyết định một
   chunk 8 bước, chế độ ổn định với xác suất `p`: `h = 8` chỉ hoà
   `h = 1` tại `p* = 0,8014`, nhưng `h = 2` là lựa chọn tốt nhất
   trên 50/101 điểm lưới `p` (h = 1: 33, h = 4: 16, h = 8: chỉ 2).
   So sánh "ngắn nhất vs dài nhất" phóng đại vùng mà hai cực đoan
   quan trọng; phần lớn không gian chế độ thuộc về horizon giữa.
5. **Heuristic cue phải rất chính xác mới thắng cố định.** Cue báo
   động → `h = 1`, không báo → `h = 8`, tại `p = 1/2`: cue hoàn hảo
   đạt 83,63% (4,5 lần gọi) so cố định tốt nhất 80,38% (4 lần gọi),
   nhưng độ chính xác sens = spec = 0,8 chỉ đạt 78,59% — thua cố
   định. Ngưỡng hoà là sens = spec = 0,8711; census 121 ô
   (sens, spec) có 111 ô cue thua cố định tốt nhất. Đây là vùng mà
   policy học theo trạng thái có đất diễn thật: cue yếu hơn ngưỡng
   không phải baseline yếu, nó là baseline âm.
6. **Chi phí truy vấn chỉ đổi lựa chọn qua ngưỡng rời rạc.** Cảnh
   chuẩn `d = 2%`, mục tiêu thành công − λ·lần gọi: `h = 4` tối ưu
   tới λ = 0,00371, `h = 5` tới λ = 0,01102, `h = 6` tới λ = 0,02863.
   Dưới ngưỡng đầu tiên, tối ưu chỉ-theo-thành-công và tối ưu có chi
   phí trùng nhau — "ít lần gọi hơn" khi đó là hệ quả miễn phí của
   cơ chế phạt replan, không phải bằng chứng policy đã học đánh đổi
   chi phí.
7. **Học horizon từ dữ liệu hữu hạn: gần ngưỡng thì dữ liệu không
   cứu được.** Ước lượng thành công `h = 1` và `h = 8` từ `n`
   episode mỗi horizon rồi chọn cao hơn: tại `p = 1/2` (chênh 15,17
   điểm) P(chọn sai) giảm 18,35% → 5,05% khi `n` đi 5 → 40. Tại
   `p = 3/4` (chênh chỉ 2,58 điểm) P(chọn sai) đứng yên quanh
   30–34% ở mọi `n` tới 40 và regret giữ ~0,87 điểm — tăng dữ liệu
   8 lần không mua được gì khi hai horizon gần hoà. Dịch chuyển chế
   độ còn tệ hơn: horizon chọn tại `p` huấn luyện là dưới tối ưu tại
   `p` kiểm tra trong 78/121 ô (huấn luyện, kiểm tra).

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 -m benchmarks.bench             # 8 bảng exact
```

## English summary

Exact toy Semi-MDP models (all `Fraction`, standard library only) of
adaptive execution-horizon selection for VLA models, inspired by the
PlanSpan abstract (arXiv:2612.36206) without reproducing its system or
numbers. Open-loop steps get riskier with staleness (hazard
a + b·(i−1)); each replan additionally fails with probability d, the
lab's explicit encoding of coordination loss. With d = 0 there is no
trade-off at all: h = 1 wins monotonically and the adaptive DP queries
every step. A 1% replan penalty already moves the optimum to h = 3
(77.80% with 8 queries vs 70.37% with 24). On a two-phase episode the
adaptive DP beats the best fixed horizon on both metrics (56.42%/10
queries vs 49.20%/12), but reversing the phase order flips the query
comparison, and across a 100-cell census the DP dominates on both
metrics in only 62 cells. Success as a function of exact query count
is hump-shaped — queries past the peak actively hurt. In an 8-step
wager, h = 8 only ties h = 1 at P(stable) = 0.8014 while the
intermediate h = 2 is optimal on half the regime grid. A cue heuristic
needs sensitivity = specificity above 0.8711 to beat the best fixed
horizon (111/121 census cells lose). Query cost changes the choice
only past discrete lambda thresholds, and finite-sample horizon
learning stalls near ties: at a 2.58pp success gap, P(pick wrong)
stays near one third from n = 5 to n = 40, while regime shift makes
the train-chosen horizon suboptimal in 78/121 cells.

## Giấy phép

MIT.
