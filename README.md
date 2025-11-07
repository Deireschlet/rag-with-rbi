# Political Unrest Analysis 🔥

Analyze news articles to detect and measure political unrest using statistical methods and AI.

## 📊 What It Does

This project analyzes 60,000+ news articles to identify political unrest by:
- Detecting protests, violence, and political instability
- Extracting countries from article text
- Calculating unrest scores and severity levels
- Generating visualizations and reports

## 🚀 Quick Start

### 1. Basic Analysis (No API Key Needed)
```bash
python main.py
```
**Output:** `news_analysis_results.csv` with unrest metrics for each article

### 2. Enhanced Country Analysis (Recommended)
```bash
python enhanced_country_analysis.py
```
**Output:** 
- `enhanced_analysis_report.txt` - Detailed insights
- `enhanced_analysis_results.csv` - Data with extracted countries
- `visualizations/` - 3 charts (countries, topics, comparison)

### 3. Statistical Visualizations
```bash
python visualization_analysis.py
```
**Output:** `visualizations/` with 5 professional charts

### 4. AI-Powered Analysis (Optional - Requires API Key)
```bash
python advanced_analysis.py
```
**Output:** Deep insights using LlamaIndex + LLM (GPT-4 or Ollama)

## 📁 Project Workflow

```
DS_Academy___Country_News_2025.parquet  (Input: 60K articles)
                    ↓
         ┌──────────┴──────────┐
         ↓                      ↓
    main.py              enhanced_country_analysis.py
(Basic metrics)          (Extract real countries)
         ↓                      ↓
news_analysis_results.csv    enhanced_analysis_report.txt
                              enhanced_analysis_results.csv
                              visualizations/*.png
         ↓
visualization_analysis.py  →  More charts
         ↓
advanced_analysis.py       →  AI insights (optional)
```

## 🔍 Key Features

### Data Structure
- **Input:** Parquet file with columns: `title`, `text`, `entity_of_interest`, `load_date`
- **Topics:** 3 categories (politics, geopolitical-risk, sovereigns)
- **Countries:** Extracted from text (191 countries identified)

### Metrics Calculated
- **Unrest Score:** Weighted composite of protests, violence, instability
- **Severity Levels:** Low / Medium / High / Critical
- **Categories:** 5 types (protest, violence, government action, instability, opposition)

### Top Findings
- **Most Coverage:** United States (29,372 articles), Russia (11,451), Ukraine (9,251)
- **Highest Unrest:** Yemen (14.36 avg), Lebanon (12.74), Pakistan (11.22)
- **Critical Incidents:** 1,266 articles with score > 30

## 📊 Output Files

| File | Description |
|------|-------------|
| `enhanced_analysis_report.txt` | Main report with country & topic analysis |
| `enhanced_analysis_results.csv` | Full dataset with metrics & countries |
| `news_analysis_results.csv` | Basic metrics only |
| `statistical_report.txt` | Statistical breakdown |
| `visualizations/*.png` | 8 charts total |

## 🛠️ Setup

```bash
# Install dependencies
uv pip install pandas pyarrow matplotlib seaborn

# For AI analysis (optional)
uv pip install llama-index llama-index-llms-openai python-dotenv
```

## 💡 Use Cases

- **Risk Assessment:** Identify countries with high political instability
- **Research:** Study patterns in protests and conflicts
- **Monitoring:** Track unrest trends over time
- **Intelligence:** Extract insights from large news datasets

This project was an exercise developed during the RBI RAG workshop.