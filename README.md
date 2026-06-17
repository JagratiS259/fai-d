# 🏢 Company Data & RAG Platform

Streamlit web app — FAISS vector search + Grok (xAI) streaming answers.

```
Document → Chunker → Embedder → FAISS Index
                                      ↓
Question → Embed → Search → Top-K Chunks → Grok (stream) → Answer
```

## Stack

| Layer | Tech |
|---|---|
| UI | Streamlit |
| LLM | Grok (`grok-3-mini`) via xAI API |
| Embeddings | `all-MiniLM-L6-v2` (local, no API needed) |
| Vector store | FAISS flat L2 index |

---

## Run locally

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/company-rag-streamlit
cd company-rag-streamlit

# 2. Install
pip install -r requirements.txt

# 3. Set API key
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit secrets.toml → paste your xAI key

# 4. Run
streamlit run app.py
```

Open http://localhost:8501

---

## Deploy to Streamlit Cloud (free)

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/company-rag-streamlit.git
   git push -u origin main
   ```

2. **Create app on Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click **New app**
   - Select your repo → branch `main` → file `app.py`
   - Click **Deploy**

3. **Add your secret**
   - In Streamlit Cloud → your app → **Settings → Secrets**
   - Paste:
     ```toml
     XAI_API_KEY = "xai-your-key-here"
     ```
   - Click **Save** — app restarts automatically

That's it. Your app is live at `https://YOUR_USERNAME-company-rag-streamlit-app-XXXXX.streamlit.app`

---

## Deploy to other platforms

### Railway
```bash
railway login
railway new
railway up
railway variables set XAI_API_KEY=xai-your-key-here
```

### Render
- New **Web Service** → connect repo
- Build: `pip install -r requirements.txt`
- Start: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Add env var `XAI_API_KEY`

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

---

## Features

- **Sidebar** — add/select companies, save/load to JSON
- **Data tab** — metrics, document library, add & index new docs live
- **Ask AI tab** — streaming Grok answers with retrieved chunk inspector
- **Multi-turn** — full conversation history per company
- **Persistence** — save companies to `companies.json`, reload anytime

## Get your xAI API key

→ [console.x.ai](https://console.x.ai)
