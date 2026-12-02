# Trợ lý đọc báo thông minh

Trợ lý hỏi đáp tin tức tiếng Việt trên Streamlit. Ứng dụng tìm kiếm, tóm tắt, phân loại và trả lời câu hỏi về các bài báo từ **VnExpress**, **Tuổi Trẻ** và **Tiền Phong**, bằng văn bản hoặc giọng nói.

- **Tìm kiếm kết hợp:** tìm theo từ khóa (SQLite FTS5) và theo ngữ nghĩa (PhoBERT + FAISS).
- **Hỏi đáp có nguồn:** câu trả lời do mô hình ngôn ngữ chạy cục bộ qua Ollama sinh ra, dựa trên các đoạn bài báo tìm được.
- **Tóm tắt bài báo** bằng ViT5, **phân loại chủ đề** và **gợi ý bài nên đọc**.
- **Ba chế độ tương tác:** gõ văn bản, nhấn để nói, và hội thoại rảnh tay (tự nhận biết khi bạn ngừng nói và đọc câu trả lời).

## Yêu cầu

- **Python 3.12**
- **[Ollama](https://ollama.com/download)** để chạy mô hình ngôn ngữ cục bộ
- **Kết nối Internet** khi tải mô hình lần đầu và khi dùng giọng nói (nhận dạng giọng nói dùng dịch vụ của Google)
- **GPU NVIDIA** (không bắt buộc): tăng tốc tóm tắt và tìm kiếm ngữ nghĩa; 4 GB VRAM là đủ

## Cài đặt

### 1. Môi trường Python

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Muốn dùng GPU, cài PyTorch bản CUDA **trước** rồi mới cài `requirements.txt`:

```bash
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. Tải mô hình

Ứng dụng đọc PhoBERT và ViT5 từ thư mục `models/` và không tự tải hai mô hình này. Tải một lần bằng lệnh sau (khoảng 1,4 GB):

```bash
python -c "from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM; m='vinai/phobert-base'; AutoTokenizer.from_pretrained(m).save_pretrained('models/phobert'); AutoModel.from_pretrained(m).save_pretrained('models/phobert'); m='VietAI/vit5-base-vietnews-summarization'; AutoTokenizer.from_pretrained(m).save_pretrained('models/vit5_summarization'); AutoModelForSeq2SeqLM.from_pretrained(m).save_pretrained('models/vit5_summarization')"
```

| Mô hình | Dùng để | Thư mục |
|---|---|---|
| [`vinai/phobert-base`](https://huggingface.co/vinai/phobert-base) | Vector ngữ nghĩa cho tìm kiếm | `models/phobert/` |
| [`VietAI/vit5-base-vietnews-summarization`](https://huggingface.co/VietAI/vit5-base-vietnews-summarization) | Tóm tắt bài báo | `models/vit5_summarization/` |
| Giọng đọc Piper tiếng Việt | Đọc câu trả lời | `models/piper/`, **tự tải** lần đầu đọc |

Tải mô hình ngôn ngữ cho Ollama:

```bash
ollama pull sailor2:1b
```

Muốn dùng mô hình khác, tải nó bằng `ollama pull` rồi đặt biến môi trường `LLM_MODEL` (xem [Cấu hình](#cấu-hình)).

### 3. Chuẩn bị dữ liệu

Chạy lần lượt từ thư mục gốc của dự án. Bước thu thập mất nhiều thời gian nhất.

```bash
# Thu thập bài báo vào data/news.jsonl, rồi bổ sung toàn văn còn thiếu
python -m crawler.process
python -m crawler.postprocess

# Nhập vào SQLite (data/news.db) và lập chỉ mục tìm kiếm toàn văn
python -m database.import_jsonl

# Tạo chỉ mục vector FAISS (data/vector_db/)
python -m nlp.vector_store

# Thống kê từ khóa dùng khi đọc câu hỏi (không bắt buộc; nếu bỏ qua,
# ứng dụng tự tạo ở câu hỏi đầu tiên, mất khoảng 3–4 phút)
python -m nlp.keyword_stats
```

### 4. Huấn luyện bộ phân loại chủ đề

Bộ phân loại ý định đã có sẵn trong `data/intent_classifier.joblib`. Bộ phân loại chủ đề bài báo cần huấn luyện từ dữ liệu vừa thu thập.

Mọi bộ phân loại dùng chung một cách chia dữ liệu phân tầng **70/15/15** (`nlp/data_split.py`): 70% để huấn luyện, 15% để chọn siêu tham số (hoặc epoch tốt nhất với PhoBERT), 15% để kiểm thử. TF-IDF và PhoBERT được kiểm thử trên cùng một tập bài báo.

```bash
# Bắt buộc: TF-IDF + Logistic Regression, chạy nhanh
python -m nlp.train_text_classifier

# Không bắt buộc: PhoBERT tinh chỉnh, chính xác hơn, nên có GPU.
# Khi có mô hình này, ứng dụng dùng nó thay cho TF-IDF.
python -m nlp.train_phobert_classifier
```

Nếu sửa `data/intent_dataset.csv`, huấn luyện lại bộ phân loại ý định bằng `python -m nlp.train_intent_classifier`.

## Chạy ứng dụng

Đảm bảo Ollama đang chạy, rồi:

```bash
streamlit run app.py
```

Mở `http://localhost:8501` và chọn chế độ ở thanh bên:

- **Văn bản:** gõ câu hỏi, tên nhân vật, chủ đề, hoặc lệnh như "tóm tắt bài số 1".
- **Nhấn để nói:** ghi âm một câu hỏi rồi gửi.
- **Hội thoại rảnh tay:** bật **Micro** rồi nói tự nhiên; câu trả lời được đọc to. Trình duyệt sẽ hỏi quyền dùng micro.

## Cấu hình

Các tùy chọn đặt qua biến môi trường. Tất cả đều có giá trị mặc định nên không bắt buộc.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `LLM_MODEL` | `sailor2:1b` | Mô hình Ollama dùng để trả lời |
| `TTS_VOICE` | `vi_VN-csa-voice-piper-v3-medium` | Giọng đọc Piper |
| `TTS_HF_REPO` | `CakeByVPBank/piper-pgl-v4-vi_VN-version39_epoch39` | Kho Hugging Face chứa giọng đọc |
| `TTS_SPEAKER_ID` | `1` | Người đọc trong mô hình giọng |
| `VOICE_SERVER_USE_STUN` | `0` | Đặt `1` khi máy chủ chạy ở máy khác với trình duyệt (sau NAT) |
| `VOICE_END_SILENCE_SECONDS` | `1.6` | Khoảng lặng (giây) để coi là đã nói xong |
| `VOICE_VAD_RMS_THRESHOLD` | `450` | Ngưỡng âm lượng để bắt đầu nhận giọng nói |

Giao diện (màu, phông chữ, chế độ sáng/tối) cấu hình trong `.streamlit/config.toml`.

## Kiểm thử và đánh giá

```bash
# Kiểm thử đơn vị
python -m unittest discover -s tests

# Đánh giá các thành phần: ý định, chủ đề, truy xuất, hỏi đáp, tóm tắt
python evaluate_all_models.py

# So sánh các mô hình tóm tắt (Lead-k, TextRank, PhoBERT, ViT5, mT5)
python -m evaluation.summarization_benchmark --limit 200
```

Kết quả đánh giá lưu trong `reports/`. Thêm `--help` sau mỗi lệnh để xem các tùy chọn.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `app.py` | Ứng dụng Streamlit |
| `config/` | Đường dẫn và cấu hình chung |
| `crawler/` | Thu thập bài báo |
| `database/` | Cơ sở dữ liệu SQLite và tìm kiếm toàn văn |
| `nlp/` | Tìm kiếm ngữ nghĩa, phân loại ý định và chủ đề, xử lý hội thoại, gợi ý bài báo |
| `rag/` | Truy xuất và sinh câu trả lời |
| `processing/` | Chia đoạn, tách câu, tóm tắt |
| `voice/` | Nhận dạng giọng nói, phát hiện lời nói, đọc câu trả lời |
| `evaluation/` | Độ đo và benchmark tóm tắt |
| `tests/` | Kiểm thử đơn vị |
| `data/`, `models/`, `reports/` | Dữ liệu, mô hình và kết quả tạo ra khi chạy (không nằm trong git, trừ bộ phân loại ý định) |
