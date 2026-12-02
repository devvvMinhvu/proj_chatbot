# Trợ lý đọc báo thông minh (nhánh `notebook`)

Trợ lý hỏi đáp tin tức tiếng Việt chạy trên GPU của Google Colab, với dữ liệu từ **VnExpress**, **Tuổi Trẻ** và
**Tiền Phong**. Nhánh này thay hệ thống quy tắc ở `main` bằng một gói `newsbot` cấu hình hoàn toàn bằng YAML:

- **Tìm kiếm kết hợp:** BM25 (âm tiết + cặp âm tiết) và vector `BAAI/bge-m3` trong FAISS, gộp bằng Reciprocal Rank
  Fusion, xếp hạng lại bằng `BAAI/bge-reranker-v2-m3`.
- **Chatbot trò chuyện được:** LLM trò chuyện mặc định là `sailor2:8b` (Ollama), mô hình tối ưu cho tiếng Việt và Đông
  Nam Á. Trợ lý trò chuyện, tìm kiếm, xem tin mới, hỏi đáp, giải thích bối cảnh, tóm tắt, so sánh, phân loại và gợi ý.
  Danh sách bài có lời giới thiệu ngắn và câu hỏi mở; sau mỗi câu trả lời có 2–3 câu hỏi gợi ý để bấm tiếp.
- **Bộ điều phối lai, không cần mô hình thứ hai** (xem [Bộ điều phối](#bộ-điều-phối)): quy tắc đọc các chi tiết được
  nói ra (bài số mấy, báo, chuyên mục, thời gian, số lượng), một bộ phân loại trên vector `bge-m3` và chính LLM trò
  chuyện cùng bỏ phiếu chọn hành động; khi cả hai không chắc, trợ lý hỏi lại.
- **Trả lời và giải thích có dẫn nguồn** `[1]`, `[2]` dựa trên các đoạn bài báo tìm được; nói rõ khi tin tức không
  có thông tin.
- **Tóm tắt** bằng LLM (hoặc ViT5), **phân loại chủ đề** bằng hồi quy logistic trên vector bài báo, **gợi ý bài** theo
  vector với MMR để đa dạng.
- **Bộ đánh giá QA / truy xuất:** LLM soạn câu hỏi – đáp án – câu bằng chứng (kèm câu hỏi *không có* đáp án trong
  tin), bộ lọc tự động, nhóm kiểm tra trên bảng tính; đo Recall@k, MRR, nDCG, Exact Match, F1, chấm bằng một LLM khác
  họ, kèm khoảng tin cậy 95%.
- **Giao diện Streamlit** (gõ chữ hoặc nhấn để nói, đọc to câu trả lời), chạy trên Colab qua cổng proxy của Colab.

## Chạy trên Colab

1. Mở [`notebooks/newsbot_colab.ipynb`](https://colab.research.google.com/github/devvvMinhvu/proj_chatbot/blob/notebook/notebooks/newsbot_colab.ipynb)
   và chọn *Runtime → Change runtime type → T4 GPU*.
2. Đặt `news.jsonl` (từ bộ thu thập) vào `Google Drive/MyDrive/newsbot/`, hoặc tải lên khi ô **Dữ liệu** hỏi.
3. Chạy lần lượt các ô. Chỉ mục, bộ phân loại, bộ câu hỏi và báo cáo được lưu trong thư mục Drive đó.
4. Ô cuối mở giao diện chatbot.

### Từ dòng lệnh (Colab CLI)

[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) chạy trên Linux/macOS (trên Windows: dùng WSL).

```bash
colab new -s nb --gpu T4
colab upload -s nb news.jsonl.gz /content/newsbot_data/news.jsonl.gz
colab exec -s nb -f notebooks/newsbot_colab.ipynb     # hoặc một script .py
colab stop -s nb
```

## Cấu hình

Mọi mô hình, đường dẫn và tham số nằm trong [`configs/default.yaml`](configs/default.yaml). Không cần sửa code để đổi:

```bash
NEWSBOT_CONFIG=configs/a100.yaml          # thêm file YAML ghi đè (phân cách bằng dấu phẩy)
NEWSBOT__llm__model=sailor2:8b            # ghi đè một giá trị: NEWSBOT__mục__khóa
NEWSBOT_DATA_ROOT=/content/drive/MyDrive/newsbot
```

| Thành phần | Mặc định (T4) | Gợi ý thay thế |
|---|---|---|
| LLM trò chuyện | `sailor2:8b` (Ollama, 4-bit) | `qwen3:8b`, `gemma3:12b`, máy chủ OpenAI-compatible (`llm.backend: openai`) |
| LLM soạn bộ đánh giá | `qwen3:14b` | `qwen3:32b` trên GPU lớn |
| LLM chấm bộ đánh giá | `gemma3:12b` (khác họ với mô hình soạn và mô hình trò chuyện) | `gemma3:27b` trên GPU lớn |
| Bộ điều phối | `hybrid` (quy tắc + bộ phân loại + phiếu của LLM trò chuyện) | `llm` (LLM điền kế hoạch JSON, để so sánh) |
| Soạn / gán nhãn bộ điều phối | `qwen3:14b` / `gemma3:12b` | |
| Vector | `BAAI/bge-m3` | `AITeamVN/Vietnamese_Embedding`, `Qwen/Qwen3-Embedding-0.6B` |
| Xếp hạng lại | `BAAI/bge-reranker-v2-m3` | `AITeamVN/Vietnamese_Reranker` |
| Tóm tắt | LLM | `vit5` (`VietAI/vit5-base-vietnews-summarization`), `lead` |

Đổi mô hình vector hoặc cách chia đoạn thì chỉ mục tự báo cần xây lại.

## Lệnh

```bash
pip install -r requirements.txt
python -m newsbot.cli info                    # cấu hình và đường dẫn dữ liệu
python -m newsbot.cli setup --eval-models     # khởi động Ollama, tải mô hình
python -m newsbot.cli build-index
python -m newsbot.cli train-classifier
python -m newsbot.cli ask "Tin mới về giá vàng" "Tóm tắt bài số 1"
python -m newsbot.cli draft-evalset --n 300
python -m newsbot.cli evaluate
python -m newsbot.cli draft-routeset --n 400  # tin nhắn có nhãn cho bộ điều phối
python -m newsbot.cli train-router            # build-index cũng tự chạy khi đã có bộ này
python -m newsbot.cli evaluate-router         # so sánh bộ điều phối lai với bộ điều phối JSON cũ
python -m newsbot.cli summarization-benchmark -- --limit 200 --systems lead,textrank,phobert,vit5,llm
python -m newsbot.train_phobert               # PhoBERT tinh chỉnh so với TF-IDF (McNemar)
streamlit run app.py
python -m unittest discover -s tests
```

## Bộ đánh giá QA / truy xuất

1. `draft-evalset` lấy mẫu đoạn văn đều theo báo × chuyên mục; LLM soạn câu hỏi tự đứng được (luân phiên loại câu
   hỏi ai/gì/khi nào/ở đâu/bao nhiêu/vì sao/thế nào, buộc diễn đạt lại), đáp án ngắn và câu bằng chứng chép nguyên
   văn. Khoảng 15% là câu hỏi về cùng sự việc nhưng tin tức **không** nêu đáp án, để đo chatbot có thừa nhận không
   biết thay vì bịa hay không. Bộ lọc loại câu có bằng chứng không nằm trong đoạn, đáp án không nằm trong bằng chứng,
   câu hỏi chép lại đoạn văn, câu hỏi phụ thuộc "bài báo này", và câu trùng lặp (`eval/draft_stats.json` ghi lý do).
2. Nhóm mở `eval/qa_review.csv` (Google Sheets), điền `verified` = 1/0, sửa ở `corrected_question`/`corrected_answer`;
   với câu `answerable` = 0, kiểm tra rằng tin tức thật sự không có đáp án.
3. `evaluate` chỉ dùng câu `verified = 1` (khi có) và ghi `reports/eval-<thời gian>/summary.md`:
   - truy xuất cho từng hệ thống (`bm25`, `dense`, `hybrid`, `hybrid_rerank`): Recall@1/3/5/10, MRR@10, nDCG@10
     theo bài, và Recall@k theo đoạn chứa câu bằng chứng;
   - hỏi đáp qua toàn bộ chatbot: Exact Match, F1 theo âm tiết, tỉ lệ chứa đáp án, tỉ lệ trích đúng bài gốc, và
     tỉ lệ đúng do LLM chấm;
   - câu không có đáp án: tỉ lệ chatbot thừa nhận không tìm thấy, tỉ lệ khẳng định một đáp án (bịa);
   - kết quả tách theo mức câu hỏi chép từ ngữ của đoạn văn (thấp/cao), vì câu chép nhiều từ làm truy xuất dễ hơn thực tế.

   Mọi tỉ lệ có khoảng tin cậy bootstrap 95%. Với vài chục câu, khoảng này rộng: đừng kết luận từ chênh lệch nằm trong
   khoảng. Điểm số chỉ có ý nghĩa sau khi nhóm đã kiểm tra bộ câu hỏi.

## Bộ điều phối

Mỗi tin nhắn được quyết định qua ba bước, chỉ dùng các mô hình vốn đã nạp (`bge-m3` và LLM trò chuyện):

1. **Quy tắc** ([`newsbot/slots.py`](newsbot/slots.py)) đọc chi tiết người dùng nói ra: số thứ tự bài ("bài 2",
   "bài 1 và 3", "bài cuối", "không phải bài 2"), bài đang mở ("bài này"), báo, chuyên mục, thời gian ("tuần trước",
   "3 ngày qua"), số bài ("5 bài"), độ dài tóm tắt ("2 câu"). Bộ lọc **chỉ** có khi người dùng nói ra, nên không còn
   bộ lọc tự bịa hay bộ lọc của chủ đề cũ dính sang chủ đề mới. Tin nhắn chỉ thu hẹp danh sách vừa xem ("chỉ lấy báo
   Tuổi Trẻ thôi", "5 bài thôi", "bài khác") giữ nguyên yêu cầu trước.
2. **Hành động** do hai phiếu bầu:
   - hồi quy logistic trên vector `bge-m3` của tin nhắn (đã che tên báo, ngày, số) và bối cảnh màn hình, huấn luyện
     trên bộ tin nhắn có nhãn;
   - LLM trò chuyện chọn một chữ cái, kèm vài tin nhắn có nhãn giống nhất làm ví dụ; xác suất mỗi chữ cái lấy từ
     log-probability của Ollama (một token, khoảng 50 ms).

   Hai phiếu trùng nhau, hoặc một phiếu rất chắc (`router.strong_vote`), thì làm theo; cả hai không chắc
   (`router.min_confidence`) thì trợ lý hỏi lại một câu ngắn.
3. **Truy vấn:** khi đã có các lượt trước, LLM viết lại tin nhắn thành câu tự hiểu được (văn bản thường, không phải
   JSON); nếu không thì dùng nguyên tin nhắn.

Không có gì gắn với bộ dữ liệu: tên báo và chuyên mục đọc từ bài báo (thêm tên gọi khác ở `data.source_aliases`),
các từ tiếng Việt về thời gian và cách gọi bài nằm trong [`configs/lexicon_vi.yaml`](configs/lexicon_vi.yaml).
"Hôm nay" tính từ ngày hiện tại hoặc bài mới nhất (`router.date_anchor`) cho bộ dữ liệu cũ.

**Bộ tin nhắn có nhãn** (`draft-routeset`): `qwen3:14b` viết tin nhắn theo hành động, bối cảnh màn hình, chủ đề lấy từ
bài báo hiện có, và phong cách viết luân phiên (không dấu, viết tắt kiểu nhắn tin, gõ nhầm, rất ngắn, dài dòng…);
`gemma3:12b` gán nhãn độc lập mà không biết hành động dự định. Tin nhắn gần trùng bị loại; tập kiểm tra chia theo chủ
đề nên chủ đề kiểm tra không xuất hiện khi huấn luyện. Nhóm mở `eval/route_review.csv` (các câu hai mô hình bất đồng
nằm đầu), điền `verified` = 1/0 và sửa ở `corrected_action`. Tin nhắn thật của người dùng thử nghiệm đặt vào
`eval/route_real.csv` (cột `message`, `action`, tùy chọn `has_list`, `has_open`, `last_action`) và luôn thuộc tập
kiểm tra. Khi đổi bộ dữ liệu, chạy lại `draft-routeset` để chủ đề và tên báo theo dữ liệu mới.

`evaluate-router` đo độ chính xác (khoảng tin cậy 95%) của bộ điều phối lai, từng phiếu riêng, và bộ điều phối JSON cũ
trên cùng tập kiểm tra, tách theo loại tin nhắn và phong cách viết; ghi `reports/route-<thời gian>/summary.md`.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `configs/` | Cấu hình YAML |
| `newsbot/` | Dữ liệu, chia đoạn, chỉ mục, truy xuất, LLM, trợ lý, tóm tắt, phân loại, gợi ý |
| `newsbot/eval/` | Bộ câu hỏi, độ đo, benchmark tóm tắt, kiểm định ý nghĩa |
| `newsbot/summarizers/` | Các hệ thống tóm tắt được so sánh |
| `notebooks/` | Notebook Colab |
| `crawler/` | Thu thập bài báo |
| `voice/` | Nhận dạng giọng nói và đọc câu trả lời (Piper) |
| `app.py` | Giao diện Streamlit |
