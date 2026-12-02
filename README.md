# Trợ lý đọc báo thông minh (nhánh `notebook`)

Trợ lý hỏi đáp tin tức tiếng Việt chạy trên GPU của Google Colab, với dữ liệu từ **VnExpress**, **Tuổi Trẻ** và
**Tiền Phong**. Nhánh này thay hệ thống quy tắc ở `main` bằng một gói `newsbot` cấu hình hoàn toàn bằng YAML:

- **Tìm kiếm kết hợp:** BM25 (âm tiết + cặp âm tiết) và vector `BAAI/bge-m3` trong FAISS, gộp bằng Reciprocal Rank
  Fusion, xếp hạng lại bằng `BAAI/bge-reranker-v2-m3`.
- **Chatbot trò chuyện được:** mỗi tin nhắn được LLM (mặc định `sailor2:8b` qua Ollama, mô hình tối ưu cho tiếng Việt
  và Đông Nam Á) đọc trong ngữ cảnh hội thoại và chuyển thành một kế hoạch JSON: trò chuyện, tìm kiếm, tin mới, hỏi
  đáp, giải thích bối cảnh, tóm tắt, so sánh, phân loại, gợi ý… Danh sách bài có lời giới thiệu ngắn và câu hỏi mở;
  sau mỗi câu trả lời có 2–3 câu hỏi gợi ý để bấm tiếp. Tên báo và chuyên mục lấy từ dữ liệu; "bài số 2", "bài này",
  "tuần trước", "trừ VnExpress" do mô hình hiểu, không có danh sách cụm từ.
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
