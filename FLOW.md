# Luồng Hoạt động Hệ thống Matching CV-JD (Pipeline Architecture)

Tài liệu này mô tả chi tiết quy trình xử lý dữ liệu từ CV đầu vào và danh sách JD để đưa ra kết quả xếp hạng tối ưu nhất, dựa trên sự kết hợp giữa Deep Learning và Logic trích xuất từ khóa.

---

## 1. Sơ đồ quy trình tổng quan

Hệ thống sử dụng cơ chế **Hybrid Scoring** (Ghi điểm hỗn hợp) để đảm bảo cả tính ngữ nghĩa sâu sắc và tính chính xác của các kỹ năng chuyên môn.

```mermaid
graph TD
    CV[CV đầu vào - PDF/Text] --> Parse[Parser & Cleaning]
    JD[Dữ liệu JD - JSON] --> Parse
    
    Parse --> Pre[Preprocessing & Word Segmentation]
    
    subgraph "Hệ thống Matching (Hybrid Engine)"
        Pre --> Path1[Semantic Path: Toàn văn CV-JD]
        Pre --> Path2[Title Path: Vị trí mong muốn vs Job Title]
        Pre --> Path3[Keyword Path: Kỹ năng chuyên môn]
        
        Path1 --> Score1[Semantic Score - 40%]
        Path2 --> Score2[Title Score - 40%]
        Path3 --> Score3[Keyword Score - 20%]
        
        Score1 --> Final[Tổng hợp Hybrid Score]
        Score2 --> Final
        Score3 --> Final
    end
    
    Final --> Rank[Xếp hạng & Đề xuất]
```

---

## 2. Chi tiết các thành phần

### Bước 1: Trình phân giải & Làm sạch (Parsing & Cleaning)
- **PDF Parser**: Sử dụng `pdfplumber` để trích xuất văn bản từ các tệp PDF, giữ nguyên cấu trúc dòng để hỗ trợ việc nhận diện vùng thông tin.
- **Cleaning**:
    - Chuyển văn bản về chữ thường (lowercase).
    - Loại bỏ Email, URL và các ký tự đặc biệt không mang ý nghĩa ngữ nghĩa.
    - **Lưu ý**: Giữ lại các ký tự kỹ thuật quan trọng như `C++`, `C#`, `React.js`, `.NET`.

### Bước 2: Tiền xử lý (Preprocessing)
- **Word Segmentation**: Sử dụng thư viện `underthesea` để tách từ cho tiếng Việt. Việc tách từ chính xác giúp model hiểu được các khái niệm phức tạp (ví dụ: "lập trình viên" là 1 thực thể thay vì 3 từ rời rạc).
- **Normalization**: Chuẩn hóa khoảng trắng và định dạng văn bản để đưa vào model Embedding.

### Bước 3: Cơ chế Matching 3 thành phần (Triple-Path Matching)

Hệ thống tính toán 3 loại điểm số độc lập để đánh giá độ phù hợp toàn diện:

1.  **Semantic Score (40%)**:
    - Sử dụng model `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-BERT).
    - Biến toàn bộ nội dung CV và JD thành các Vector 384 chiều.
    - Tính toán **Cosine Similarity** giữa hai vector.
    - *Mục tiêu*: Hiểu ngữ cảnh và nội dung tổng thể của ứng viên.

2.  **Title Score (40%)**:
    - Trích xuất "Vị trí mong muốn" từ CV và "Tiêu đề công việc" từ JD.
    - Tính toán độ tương đồng ngữ nghĩa riêng biệt cho hai chuỗi này.
    - *Mục tiêu*: Ưu tiên những ứng viên có định hướng nghề nghiệp khớp trực tiếp với vị trí tuyển dụng.

3.  **Keyword Score (20%)**:
    - Sử dụng danh mục (Tech Stack dictionary) gồm hơn 50+ kỹ năng phổ biến (Java, Python, Docker, NLP, etc.).
    - Đếm số lượng từ khóa xuất hiện đồng thời trong cả CV và JD.
    - *Mục tiêu*: Đảm bảo ứng viên đáp ứng các yêu cầu kỹ thuật "cứng" của công việc.

### Bước 4: Xếp hạng & Kết quả (Ranking)
- **Công thức tính Hybrid Score**:
  `Score = (Semantic * 0.4) + (Title * 0.4) + (Keyword * 0.2)`
- Kết quả được sắp xếp theo thứ tự giảm dần. Hệ thống trả về bảng so sánh chi tiết bao gồm các điểm thành phần và danh sách các kỹ năng (Matched Skills) mà ứng viên đáp ứng.

---

## 3. Ưu điểm của giải pháp

- **Đa chiều**: Không chỉ nhìn vào từ khóa (Keyword) mà còn hiểu được ý nghĩa (Semantic) và mục tiêu nghề nghiệp (Title).
- **Hỗ trợ Tiếng Việt**: Tận dụng tối đa các model đa ngôn ngữ và thư viện xử lý tiếng Việt chuyên dụng.
- **Tốc độ & Hiệu năng**: Chạy hoàn toàn Local, sử dụng GPU (nếu có) để tăng tốc độ Vector hóa, đảm bảo quyền riêng tư dữ liệu CV.
- **Khả năng giải thích (Explainability)**: Cung cấp chi tiết tại sao ứng viên đó phù hợp thông qua các điểm số thành phần và danh sách kỹ năng khớp.
