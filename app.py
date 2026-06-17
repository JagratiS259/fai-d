"""
Company Data & RAG Platform — Streamlit + FAISS + Grok
Deploy: streamlit run app.py
"""

import os, json, textwrap
import numpy as np
import faiss
import streamlit as st
from openai import OpenAI
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Company RAG Platform",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────
EMBED_MODEL   = "all-MiniLM-L6-v2"
CHUNK_SIZE    = 300
CHUNK_OVERLAP = 50
TOP_K         = 4
GROK_MODEL    = "grok-3-mini"
PERSIST_FILE  = "companies.json"

# ── Data models ───────────────────────────────────────────────────────
@dataclass
class Document:
    name    : str
    doc_type: str
    date    : str
    content : str = ""

    def to_index_text(self) -> str:
        return f"[{self.doc_type} | {self.name} | {self.date}]\n{self.content}"


@dataclass
class Company:
    name       : str
    sector     : str
    founded    : int
    hq         : str
    revenue    : str
    employees  : int
    description: str
    documents  : List[Document] = field(default_factory=list)

    def structured_profile(self) -> str:
        return (
            f"Company : {self.name}\n"
            f"Sector  : {self.sector}\n"
            f"Founded : {self.founded}\n"
            f"HQ      : {self.hq}\n"
            f"Revenue : ${self.revenue} (annual)\n"
            f"Staff   : {self.employees:,}\n"
            f"About   : {self.description}"
        )

    def to_dict(self) -> dict:
        return dict(
            name=self.name, sector=self.sector, founded=self.founded,
            hq=self.hq, revenue=self.revenue, employees=self.employees,
            description=self.description,
            documents=[dict(name=d.name, doc_type=d.doc_type,
                            date=d.date, content=d.content)
                       for d in self.documents],
        )


# ── Cached resources ──────────────────────────────────────────────────
@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


def get_client() -> OpenAI:
    key = st.session_state.get("xai_key") or os.environ.get("XAI_API_KEY", "")
    return OpenAI(api_key=key, base_url="https://api.x.ai/v1")


# ── Chunker ───────────────────────────────────────────────────────────
def chunk_text(text: str) -> List[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if c]


# ── FAISS store ───────────────────────────────────────────────────────
class FAISSStore:
    def __init__(self, dim: int):
        self.index  = faiss.IndexFlatL2(dim)
        self.chunks : List[str]  = []
        self.meta   : List[dict] = []

    def add(self, doc: Document, embedder):
        text   = doc.to_index_text()
        chunks = chunk_text(text)
        vecs   = embedder.encode(chunks, normalize_embeddings=True)
        self.index.add(np.array(vecs, dtype="float32"))
        for c in chunks:
            self.chunks.append(c)
            self.meta.append({"doc": doc.name, "type": doc.doc_type, "date": doc.date})

    def search(self, query: str, embedder, k: int = TOP_K) -> List[Tuple[str, dict, float]]:
        if self.index.ntotal == 0:
            return []
        q   = embedder.encode([query], normalize_embeddings=True)
        k   = min(k, self.index.ntotal)
        D, I = self.index.search(np.array(q, dtype="float32"), k)
        return [(self.chunks[i], self.meta[i], float(D[0][r]))
                for r, i in enumerate(I[0]) if i != -1]


# ── Session state init ────────────────────────────────────────────────
def init_state():
    if "companies" not in st.session_state:
        st.session_state.companies: Dict[str, Company]   = {}
    if "indexes" not in st.session_state:
        st.session_state.indexes  : Dict[str, FAISSStore] = {}
    if "histories" not in st.session_state:
        st.session_state.histories: Dict[str, List[dict]] = {}
    if "active" not in st.session_state:
        st.session_state.active = None
    if "tab" not in st.session_state:
        st.session_state.tab = "Data"
    if "xai_key" not in st.session_state:
        st.session_state.xai_key = os.environ.get("XAI_API_KEY", "")


# ── Helpers ───────────────────────────────────────────────────────────
def add_company(company: Company):
    embedder = load_embedder()
    key = company.name.lower()
    st.session_state.companies[key]  = company
    st.session_state.indexes[key]    = FAISSStore(embedder.get_sentence_embedding_dimension())
    st.session_state.histories[key]  = []
    # Index profile
    st.session_state.indexes[key].add(
        Document("Company Profile", "Profile", "2025", company.structured_profile()), embedder
    )
    for doc in company.documents:
        st.session_state.indexes[key].add(doc, embedder)


def add_document(company_name: str, doc: Document):
    embedder = load_embedder()
    key = company_name.lower()
    st.session_state.companies[key].documents.append(doc)
    st.session_state.indexes[key].add(doc, embedder)


def save_companies():
    data = {k: c.to_dict() for k, c in st.session_state.companies.items()}
    with open(PERSIST_FILE, "w") as f:
        json.dump(data, f, indent=2)


def load_companies():
    if not os.path.exists(PERSIST_FILE):
        return
    with open(PERSIST_FILE) as f:
        data = json.load(f)
    for key, c in data.items():
        company = Company(
            name=c["name"], sector=c["sector"], founded=c["founded"],
            hq=c["hq"], revenue=c["revenue"], employees=c["employees"],
            description=c["description"],
            documents=[Document(**d) for d in c.get("documents", [])],
        )
        add_company(company)


SYSTEM_PROMPT = (
    "You are a company research assistant.\n"
    "Answer using ONLY the company profile and retrieved document chunks below.\n"
    "Cite the document name when referencing specific data.\n"
    "If the answer is not in the context, say so clearly.\n\n"
    "--- COMPANY PROFILE ---\n{profile}\n\n"
    "--- RETRIEVED CONTEXT ---\n{context}"
)

SECTOR_OPTIONS = [
    "Technology", "Finance", "Healthcare", "Retail",
    "Manufacturing", "Energy", "Real Estate", "Media", "Consulting", "Other"
]
DOC_TYPES = ["Financial", "Strategy", "HR", "Compliance", "Governance", "Operations", "Legal", "Other"]
BADGE_COLORS = {
    "Financial": "green", "Strategy": "blue", "HR": "orange",
    "Compliance": "violet", "Governance": "red", "Operations": "orange",
    "Legal": "violet", "Profile": "grey", "Other": "grey",
}

SAMPLE_COMPANIES = [
    Company(
        name="Nexus Analytics", sector="Technology", founded=2018,
        hq="Austin, TX", revenue="12,400,000", employees=340,
        description="AI-powered business intelligence platform for mid-market companies.",
        documents=[
            Document("Q3 2024 Earnings", "Financial", "Oct 2024",
                "Revenue Q3 2024: $3.1M (+22% YoY). Gross margin: 71%. "
                "Operating loss: -$420K. ARR: $12.4M. Net new ARR: $1.8M. "
                "Top segment: manufacturing (38%). Cash: $8.2M, 18-month runway."),
            Document("Product Roadmap 2025", "Strategy", "Dec 2024",
                "H1 2025: predictive churn module + mobile dashboard. "
                "H2 2025: EMEA expansion, Nexus Pro at $2,500/month. "
                "Key hires: VP Sales, 3 engineers, 2 CS managers. Target ARR: $20M."),
            Document("Employee Handbook", "HR", "Jan 2024",
                "Remote-first. Core hours 10am-3pm local. Unlimited PTO (15-day min). "
                "$2,000 annual learning budget. 4-year equity vesting, 1-year cliff."),
        ]
    ),
    Company(
        name="GreenVault Capital", sector="Finance", founded=2015,
        hq="New York, NY", revenue="87,000,000", employees=120,
        description="ESG-focused private equity fund investing in sustainable infrastructure.",
        documents=[
            Document("Fund Performance Summary", "Financial", "Sep 2024",
                "Fund III AUM: $1.2B. Net IRR: 18.4%. 14 active investments. "
                "Largest: SunBridge Energy (32%). 2 exits in 2024 at 2.8x MOIC. "
                "42 institutional LPs."),
            Document("ESG Criteria Guidelines", "Compliance", "Mar 2024",
                "Carbon-reduction: 40% by 2030. Board diversity: ≥30% women. "
                "Annual ESG audit required. Exclusion: fossil fuels, single-use plastics."),
        ]
    ),
]


# ══════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════
init_state()

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏢 Company RAG")
    st.caption("FAISS + Grok · Streamlit")

    # API key
    with st.expander("⚙️ API Key", expanded=not st.session_state.xai_key):
        key_input = st.text_input(
            "xAI API Key", value=st.session_state.xai_key,
            type="password", placeholder="xai-...",
            help="Get yours at console.x.ai"
        )
        if key_input != st.session_state.xai_key:
            st.session_state.xai_key = key_input

    st.divider()

    # Load samples
    if not st.session_state.companies:
        if st.button("📦 Load sample companies", use_container_width=True):
            for sc in SAMPLE_COMPANIES:
                add_company(sc)
            st.session_state.active = list(st.session_state.companies.keys())[0]
            st.rerun()
        # Try loading from disk
        if os.path.exists(PERSIST_FILE):
            if st.button("📂 Load saved companies", use_container_width=True):
                load_companies()
                if st.session_state.companies:
                    st.session_state.active = list(st.session_state.companies.keys())[0]
                st.rerun()
    else:
        # Company list
        st.subheader("Companies")
        for key, company in st.session_state.companies.items():
            n_vec = st.session_state.indexes[key].index.ntotal
            label = f"**{company.name}**  \n{company.sector} · {len(company.documents)} docs"
            is_active = st.session_state.active == key
            btn_type = "primary" if is_active else "secondary"
            if st.button(label, key=f"sel_{key}", use_container_width=True, type=btn_type):
                st.session_state.active = key
                st.session_state.tab    = "Data"
                st.rerun()

        st.divider()

        # Add company button
        if st.button("➕ Add company", use_container_width=True):
            st.session_state.show_add_company = True

        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save", use_container_width=True):
                save_companies()
                st.success("Saved!")
        with col2:
            if st.button("📂 Load", use_container_width=True):
                load_companies()
                st.rerun()

# ── Add Company modal (via expander) ──────────────────────────────────
if st.session_state.get("show_add_company"):
    with st.container(border=True):
        st.subheader("➕ Add New Company")
        c1, c2 = st.columns(2)
        with c1:
            new_name    = st.text_input("Company name *", key="new_name")
            new_sector  = st.selectbox("Sector", SECTOR_OPTIONS, key="new_sector")
            new_founded = st.number_input("Founded", 1800, 2025, 2020, key="new_founded")
        with c2:
            new_hq       = st.text_input("Headquarters", key="new_hq")
            new_revenue  = st.text_input("Revenue (USD)", placeholder="12,400,000", key="new_revenue")
            new_employees= st.number_input("Employees", 0, 1_000_000, 100, key="new_employees")
        new_desc = st.text_area("Description", key="new_desc")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Add company", type="primary", use_container_width=True):
                if new_name:
                    co = Company(
                        name=new_name, sector=new_sector, founded=int(new_founded),
                        hq=new_hq or "Unknown", revenue=new_revenue or "0",
                        employees=int(new_employees), description=new_desc or "No description.",
                    )
                    add_company(co)
                    st.session_state.active = co.name.lower()
                    st.session_state.show_add_company = False
                    st.rerun()
                else:
                    st.error("Company name is required.")
        with col_b:
            if st.button("Cancel", use_container_width=True):
                st.session_state.show_add_company = False
                st.rerun()

# ── Main area ─────────────────────────────────────────────────────────
if not st.session_state.companies:
    st.markdown("## 👋 Welcome to Company RAG Platform")
    st.info("Add your xAI API key in the sidebar, then load sample companies or add your own.")
    st.markdown("""
**How it works:**
1. Add companies with structured profiles and documents
2. Documents are chunked → embedded → stored in a FAISS vector index
3. Ask questions — the platform retrieves the most relevant chunks and sends them to **Grok** for a grounded answer
    """)
    st.stop()

active_key = st.session_state.active
if not active_key or active_key not in st.session_state.companies:
    st.info("← Select a company from the sidebar.")
    st.stop()

company = st.session_state.companies[active_key]
store   = st.session_state.indexes[active_key]

# Header
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.title(f"🏢 {company.name}")
    st.caption(f"{company.sector} · {company.hq} · Founded {company.founded}")
with col_h2:
    tab_choice = st.radio("View", ["Data", "Ask AI ✦"], horizontal=True,
                          key="tab_radio", index=0 if st.session_state.tab == "Data" else 1)
    st.session_state.tab = tab_choice

st.divider()

# ── DATA TAB ──────────────────────────────────────────────────────────
if st.session_state.tab == "Data":

    # Metrics row
    rev_str = company.revenue.replace(",", "")
    try:
        rev_n = int(rev_str)
        rev_fmt = f"${rev_n/1e6:.1f}M" if rev_n >= 1e6 else f"${rev_n:,}"
    except Exception:
        rev_fmt = f"${company.revenue}"

    rev_per_emp = ""
    try:
        rev_per_emp = f"${int(rev_str)//company.employees:,}" if company.employees else "—"
    except Exception:
        pass

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Revenue", rev_fmt)
    m2.metric("Employees", f"{company.employees:,}")
    m3.metric("Founded", company.founded)
    m4.metric("Rev / Employee", rev_per_emp)

    st.markdown(f"**About:** {company.description}")
    st.markdown(f"**FAISS vectors:** `{store.index.ntotal}`")

    st.subheader(f"📄 Documents ({len(company.documents)})")

    for doc in company.documents:
        color = BADGE_COLORS.get(doc.doc_type, "grey")
        with st.expander(f":{color}[{doc.doc_type}] **{doc.name}** — {doc.date}"):
            st.text(doc.content if doc.content else "No content.")

    # Add document
    st.subheader("➕ Add Document")
    with st.form("add_doc_form", clear_on_submit=True):
        d1, d2, d3 = st.columns(3)
        doc_name    = d1.text_input("Document name *")
        doc_type    = d2.selectbox("Type", DOC_TYPES)
        doc_date    = d3.text_input("Date", placeholder="Jan 2025")
        doc_content = st.text_area("Content (used for RAG retrieval)", height=120)
        submitted   = st.form_submit_button("Add & Index", type="primary")
        if submitted:
            if doc_name:
                add_document(active_key, Document(
                    name=doc_name, doc_type=doc_type,
                    date=doc_date or "2025", content=doc_content
                ))
                st.success(f"✅ Indexed '{doc_name}' — {store.index.ntotal} total vectors")
                st.rerun()
            else:
                st.error("Document name is required.")

# ── ASK AI TAB ────────────────────────────────────────────────────────
else:
    if not st.session_state.xai_key:
        st.warning("⚠️ Enter your xAI API key in the sidebar to use Ask AI.")
        st.stop()

    history = st.session_state.histories[active_key]

    # Suggestion chips
    if not history:
        st.markdown("**Suggested questions:**")
        chips = st.columns(4)
        suggestions = [
            f"What does {company.name} do?",
            "Summarise the financials",
            "What is the growth strategy?",
            "How many employees?",
        ]
        for i, sug in enumerate(suggestions):
            if chips[i].button(sug, use_container_width=True):
                st.session_state.pending_question = sug
                st.rerun()

    # Chat history
    for msg in history:
        with st.chat_message(msg["role"] if msg["role"] != "ai" else "assistant"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 Retrieved chunks"):
                    for s in msg["sources"]:
                        st.caption(f"[{s['doc']}] dist={s['dist']:.3f}")
                        st.text(textwrap.fill(s["chunk"], 80))

    # Input
    pending = st.session_state.pop("pending_question", None)
    question = st.chat_input(f"Ask about {company.name}…") or pending

    if question:
        # Show user message
        with st.chat_message("user"):
            st.markdown(question)
        history.append({"role": "user", "content": question})

        # Retrieve
        embedder = load_embedder()
        hits = store.search(question, embedder, k=TOP_K)
        ctx  = "\n\n".join(
            f"[{m['doc']} | {m['type']} | {m['date']} | dist={d:.3f}]\n{chunk}"
            for chunk, m, d in hits
        ) or "No chunks retrieved."

        system   = SYSTEM_PROMPT.format(profile=company.structured_profile(), context=ctx)
        messages = [{"role": "system", "content": system}] + [
            {"role": h["role"] if h["role"] != "ai" else "assistant", "content": h["content"]}
            for h in history
        ]

        # Stream response
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full = ""
            try:
                grok = get_client()
                with grok.chat.completions.create(
                    model=GROK_MODEL, messages=messages, stream=True
                ) as stream:
                    for chunk in stream:
                        delta = chunk.choices[0].delta.content or ""
                        full += delta
                        placeholder.markdown(full + "▌")
                placeholder.markdown(full)

                sources = [{"doc": m["doc"], "dist": d, "chunk": chunk}
                           for chunk, m, d in hits]
                with st.expander("📎 Retrieved chunks"):
                    for s in sources:
                        st.caption(f"[{s['doc']}] dist={s['dist']:.3f}")
                        st.text(textwrap.fill(s["chunk"], 80))

                history.append({"role": "ai", "content": full, "sources": sources})

            except Exception as e:
                err = f"❌ Error: {e}"
                placeholder.error(err)
                history.append({"role": "ai", "content": err})

        st.session_state.histories[active_key] = history

    # Clear history
    if history:
        if st.button("🗑️ Clear conversation", use_container_width=False):
            st.session_state.histories[active_key] = []
            st.rerun()
