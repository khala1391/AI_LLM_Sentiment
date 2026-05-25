# Customer Feedback Analytics

วิเคราะห์รีวิวลูกค้าภาษาไทยด้วย **BERTopic** (topic modeling) + **Sentiment Analysis** — แสดงผลเป็น interactive dashboard พร้อม download ผลลัพธ์

---

## Features

| Stage | Description |
| --- | --- |
| **Preprocessing** | ทำความสะอาดข้อความ, map emoji → ภาษาไทย, ตรวจจับภาษาด้วย langdetect |
| **Sentiment Analysis** | จำแนก positive / neutral / negative พร้อม confidence score (lexicon-based, รองรับ HuggingFace transformer) |
| **Topic Modeling** | ค้นหาหัวข้อที่ลูกค้าพูดถึงอัตโนมัติด้วย BERTopic (UMAP + HDBSCAN + c-TF-IDF) |
| **Dashboard** | แสดงผล KPI, sentiment trend, topic distribution, heatmap และ review table แบบ interactive |
| **Export** | ดาวน์โหลดผลลัพธ์เป็น CSV พร้อมคอลัมน์ที่เพิ่มโดย pipeline |

---

## Tech Stack

- **Dashboard:** Streamlit + Plotly
- **Topic Modeling:** BERTopic, sentence-transformers, UMAP, HDBSCAN
- **Sentiment:** lexicon-based Thai (default) / HuggingFace transformer (optional)
- **NLP/Thai:** PyThaiNLP, langdetect, emoji
- **Data:** pandas, pyarrow, openpyxl

---

## Getting Started

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/khala1391/AI_LLM_Sentiment.git
cd AI_LLM_Sentiment

python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install --upgrade pip
pip install -r requirements.txt
```

### Pre-compute sample results (ทำครั้งเดียว)

สร้างผลตัวอย่างล่วงหน้าเพื่อให้ dashboard แสดงผลทันทีที่เปิด app

```bash
python scripts/precompute_sample.py
```

### Run

```bash
streamlit run app/app.py
```

เปิด `http://localhost:8501`

---

## Usage

1. **ดูผลตัวอย่างทันที** — app โหลด pre-computed sample 200 รีวิวให้อัตโนมัติ
2. **อัปโหลดข้อมูลของคุณ** — รองรับ `.csv` และ `.xlsx` (ต้องมีคอลัมน์ `review_id`, `text`, `date`)
3. **ตรวจสอบ format** — ระบบ validate 5 เงื่อนไขอัตโนมัติก่อนวิเคราะห์
4. **กด วิเคราะห์ข้อมูล** — รัน sentiment + topic modeling
5. **สำรวจ dashboard** — กรองตาม topic / sentiment, ค้นหาในรีวิว
6. **Download results** — CSV พร้อมคอลัมน์ `topic_label`, `sentiment_label`, `sentiment_score`, `clean_text` เป็นต้น
7. **Reset** — กด 🔄 Reset Sample หรือ 🗑 Clear เพื่อกลับผลตัวอย่าง

ไม่มีข้อมูล? กด **▶ Sample Data** เพื่อดู dashboard ด้วยชุดข้อมูลรีวิว 200 รายการที่มีให้

---

## Input Format

| Column | Required | Description |
| --- | --- | --- |
| `review_id` | ✅ | unique identifier (ไม่ซ้ำกัน) |
| `text` | ✅ | ข้อความรีวิว (ภาษาไทย) |
| `date` | ✅ | วันที่รีวิว เช่น `2024-01-15` |
| `rating` | optional | คะแนน 1–5 ดาว |
| `product_id` | optional | รหัสสินค้า |
| `source` | optional | ช่องทาง เช่น lazada, shopee |

ดาวน์โหลด template ได้ในหน้า app ปุ่ม **⬇ Template**

---

## Project Structure

```text
AI_LLM_Sentiment/
├── app/
│   └── app.py                   # Streamlit dashboard
├── src/
│   ├── preprocess.py            # text cleaning, emoji mapping, lang detect
│   ├── sentiment.py             # lexicon-based Thai sentiment analyser
│   ├── topic_model.py           # BERTopic wrapper with keyword fallback
│   └── aggregate.py             # KPIs, cross-tabulation, alert detection
├── scripts/
│   └── precompute_sample.py     # pre-compute sample results (run once)
├── notebooks/
│   └── analysis.ipynb           # EDA → sentiment → topic → export
├── data/
│   ├── raw/
│   │   ├── reviews_th.csv       # sample dataset (200 Thai reviews)
│   │   └── template.csv         # upload template
│   └── processed/
│       └── sample_results.csv   # pre-computed preview (committed)
├── models/
│   └── bertopic_model/          # saved BERTopic model (generated at runtime)
├── assets/                      # static assets
├── config.yaml                  # all tunable parameters
├── requirements.txt
└── .gitignore
```

---

## HuggingFace Token (optional)

การใช้ BERTopic จะดาวน์โหลด embedding model ครั้งแรก (~420 MB) ตั้ง token เพื่อเพิ่ม rate limit:

สร้างไฟล์ `.streamlit/secrets.toml`:

```toml
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

สมัคร token ได้ที่ [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

---

## Author

Yuttapong M. — [linkedin.com/in/yuttapong-m](https://www.linkedin.com/in/yuttapong-m/)
