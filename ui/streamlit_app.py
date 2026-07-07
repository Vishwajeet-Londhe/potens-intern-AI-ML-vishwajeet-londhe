import streamlit as st
import requests
import os
import json
from datetime import datetime
from typing import List, Dict, Any, Tuple

# Attempt to import engine directly for local fallback if API is not running
try:
    from app.rag.engine import RAGEngine
    LOCAL_ENGINE_AVAILABLE = True
except ImportError:
    LOCAL_ENGINE_AVAILABLE = False

# Set page config
st.set_page_config(
    page_title="Potens RAG Policy Hub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Base URL
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
HUMAN_LOG_FILE = "data/human_reviews.json"

# Inject Custom Styling
st.markdown("""
<style>
    /* Premium Font & Gradient Background */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Sidebar styling */
    .css-1d391kg {
        background-color: #0f172a;
    }
    
    /* Header styling */
    .main-header {
        font-weight: 800;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    
    /* Card design for citations */
    .citation-card {
        background-color: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        border-left: 5px solid #6366f1;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .citation-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.15);
    }
    
    .citation-title {
        font-weight: 600;
        color: #818cf8;
        font-size: 0.95rem;
        margin-bottom: 6px;
    }
    .citation-snippet {
        font-style: italic;
        color: #cbd5e1;
        background-color: rgba(15, 23, 42, 0.3);
        padding: 8px 12px;
        border-radius: 6px;
        font-size: 0.9rem;
        border-left: 3px solid rgba(129, 140, 248, 0.5);
    }
    
    /* Contradiction Cards */
    .contradiction-card {
        border-radius: 12px;
        padding: 20px;
        margin-top: 15px;
        background-color: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    
    .conflict-true {
        border-left: 6px solid #ef4444;
        background-color: rgba(239, 68, 68, 0.05);
    }
    .conflict-false {
        border-left: 6px solid #10b981;
        background-color: rgba(16, 185, 129, 0.05);
    }
    
    /* Search Trace Chunk */
    .trace-chunk {
        background-color: rgba(15, 23, 42, 0.35);
        border: 1px dashed rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 8px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session States
if "human_reviewed_logged" not in st.session_state:
    st.session_state.human_reviewed_logged = False
if "local_engine" not in st.session_state:
    st.session_state.local_engine = None

def get_engine() -> Tuple[bool, str]:
    """Checks if FastAPI backend is running; falls back to local Python class."""
    try:
        res = requests.get(f"{API_URL}/")
        if res.status_code == 200:
            return False, "API Server (FastAPI on Port 8000)"
    except requests.exceptions.ConnectionError:
        pass
        
    if LOCAL_ENGINE_AVAILABLE:
        if st.session_state.local_engine is None:
            with st.spinner("Initializing Local RAG Engine (loading database)..."):
                st.session_state.local_engine = RAGEngine()
        return True, "Local Python Engine (Fallback Mode)"
        
    return False, "OFFLINE"

# Determine execution mode
is_local, mode_label = get_engine()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=70)
    st.markdown("<h2 style='margin-top:0;'>Potens RAG Panel</h2>", unsafe_allow_html=True)
    
    # Execution mode indicator
    if mode_label == "OFFLINE":
        st.error("System Offline! No local engine files or API detected.")
    elif is_local:
        st.warning(f"Running Mode: **{mode_label}**")
        st.caption("FastAPI server was not detected. Operating completely offline directly through workspace components.")
    else:
        st.success(f"Running Mode: **{mode_label}**")
        
    st.markdown("---")
    st.markdown("### Document Index Status")
    
    # Fetch list of documents
    documents = []
    if not is_local and mode_label != "OFFLINE":
        try:
            res = requests.get(f"{API_URL}/documents")
            if res.status_code == 200:
                documents = res.json()
        except Exception:
            pass
    elif is_local:
        try:
            documents = st.session_state.local_engine.db.get_all_documents()
        except Exception:
            pass
            
    if documents:
        st.write(f"**Indexed Documents ({len(documents)}):**")
        for doc in documents:
            st.markdown(f"📄 `{doc}`")
    else:
        st.info("No documents currently indexed in vector store.")

    st.markdown("---")
    st.markdown("### Ingest/Re-index Files")
    st.caption("Triggers chunking & embedding of all PDF documents in `data/documents/`.")
    
    if st.button("🔄 Ingest Documents", use_container_width=True):
        with st.spinner("Processing documents (parsing PDFs, generating embeddings, upserting to Chroma)..."):
            success = False
            msg = ""
            if not is_local:
                try:
                    res = requests.post(f"{API_URL}/ingest")
                    if res.status_code == 200:
                        data = res.json()
                        success = True
                        msg = f"Successfully indexed {data['chunks_added']} chunks!"
                except Exception as e:
                    msg = str(e)
            else:
                try:
                    res = st.session_state.local_engine.db.ingest_directory("data/documents")
                    success = True
                    msg = f"Successfully indexed {res['chunks_added']} chunks locally!"
                except Exception as e:
                    msg = str(e)
            
            if success:
                st.success(msg)
                st.rerun()
            else:
                st.error(f"Ingestion failed: {msg}")

    st.markdown("---")
    st.caption("Potens IT Services & Consultancy Pvt. Ltd. | v1.0")


# --- MAIN INTERFACE ---
st.markdown("<h1 class='main-header'>🛡️ Potens RAG Policy Hub</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:1.1rem; margin-bottom: 25px;'>Strictly grounded, citation-backed QA and policy conflict analysis.</p>", unsafe_allow_html=True)

# Tabs
tab_ask, tab_contradict, tab_eval = st.tabs([
    "💬 Ask Policies", 
    "⚖️ Contradiction Detector", 
    "📊 Evaluation & Logs"
])

# -----------------
# TAB 1: ASK POLICIES
# -----------------
with tab_ask:
    st.markdown("### Ask a Policy Question")
    st.caption("Ask anything in English, Spanish, French, etc. The system will respond in the same language with citations.")

    col_q, col_conf = st.columns([3, 1])
    
    with col_q:
        query_input = st.text_input("Enter your query:", placeholder="e.g. What are the remote working hours compared to in-office?", key="query_in")
    with col_conf:
        search_depth = st.slider("Retrieval Count (Top K)", min_value=3, max_value=15, value=10, step=1)

    if st.button("🔍 Run Query", type="primary"):
        if not query_input.strip():
            st.error("Please enter a question.")
        else:
            with st.spinner("Searching document index and constructing response..."):
                response = None
                error_msg = ""
                
                if not is_local:
                    try:
                        res = requests.post(f"{API_URL}/ask", json={
                            "query": query_input,
                            "top_k_retrieval": search_depth,
                            "top_k_rerank": 3
                        })
                        if res.status_code == 200:
                            response = res.json()
                        else:
                            error_msg = res.json().get("detail", "API Error")
                    except Exception as e:
                        error_msg = str(e)
                else:
                    try:
                        response = st.session_state.local_engine.ask(
                            query=query_input,
                            top_k_retrieval=search_depth,
                            top_k_rerank=3
                        )
                    except Exception as e:
                        error_msg = str(e)

                if response:
                    # Save query in session state for human gate interaction
                    st.session_state.last_response = response
                    st.session_state.last_query = query_input
                    st.session_state.human_reviewed_logged = False
                else:
                    st.error(f"Failed to fetch answer: {error_msg}")

    # Display Answer if available
    if "last_response" in st.session_state:
        resp = st.session_state.last_response
        q = st.session_state.last_query
        
        st.markdown("---")
        
        # Display Confidence Gauge
        conf = resp["confidence"]
        requires_verification = resp["requires_human_verification"]
        
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"#### Answer:")
            st.write(resp["answer"])
        with c2:
            st.markdown("#### Retrieval Quality:")
            
            # Match coloring based on confidence
            if conf >= 0.8:
                st.success(f"Confidence: **{conf:.0%}** (High)")
            elif conf >= 0.5:
                st.warning(f"Confidence: **{conf:.0%}** (Medium)")
            else:
                st.error(f"Confidence: **{conf:.0%}** (Low)")
                
            if requires_verification:
                st.error("⚠️ Human Gating Triggered")
                st.caption("Answer confidence fell below the safety threshold (70%). Verification required.")

        # HUMAN-IN-THE-LOOP GATE PANEL
        if requires_verification:
            st.markdown("### 🛠️ Human-in-the-Loop Gating Panel")
            with st.expander("Review & Verify Response", expanded=True):
                st.info("As an operator, you must verify the accuracy of the answer compared to the source citations below.")
                
                # Checkbox option to override
                human_action = st.radio("Operator Action:", [
                    "Approve answer as generated",
                    "Provide custom override/correct answer"
                ])
                
                custom_override_text = ""
                if human_action == "Provide custom override/correct answer":
                    custom_override_text = st.text_area("Corrected Answer:", value=resp["answer"])
                    
                operator_notes = st.text_input("Operator Notes/Audit Log:", placeholder="e.g. Verified with HR, corrected hours")
                
                if st.button("💾 Approve & Log Decision", type="secondary") and not st.session_state.human_reviewed_logged:
                    # Save to local file
                    os.makedirs("data", exist_ok=True)
                    log_entry = {
                        "timestamp": datetime.now().isoformat(),
                        "query": q,
                        "generated_answer": resp["answer"],
                        "confidence": conf,
                        "citations": resp["citations"],
                        "operator_action": human_action,
                        "final_answer": custom_override_text if human_action == "Provide custom override/correct answer" else resp["answer"],
                        "operator_notes": operator_notes
                    }
                    
                    # Read existing
                    logs = []
                    if os.path.exists(HUMAN_LOG_FILE):
                        try:
                            with open(HUMAN_LOG_FILE, "r", encoding="utf-8") as lf:
                                logs = json.load(lf)
                        except Exception:
                            pass
                    
                    logs.append(log_entry)
                    with open(HUMAN_LOG_FILE, "w", encoding="utf-8") as lf:
                        json.dump(logs, lf, indent=2)
                        
                    st.session_state.human_reviewed_logged = True
                    st.success("Human decision logged successfully! This response is now verified.")
                elif st.session_state.human_reviewed_logged:
                    st.info("Decision already logged for this query.")

        # DISPLAY CITATIONS
        st.markdown("### 📌 Document Citations")
        citations = resp.get("citations", [])
        if citations:
            # Render citations in a grid
            cols = st.columns(min(len(citations), 3))
            for idx, cit in enumerate(citations):
                col_idx = idx % len(cols)
                with cols[col_idx]:
                    st.markdown(f"""
                    <div class="citation-card">
                        <div class="citation-title">📄 {cit['source_file']} (Page {cit['page_number']})</div>
                        <div class="citation-snippet">"{cit['snippet']}"</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No sources were cited for this answer (hallucination guard active or no docs cover the topic).")

        # SEARCH TRACE PANEL
        st.markdown("### 🔍 Search Retrieval Trace")
        with st.expander("Show step-by-step retrieval & reranking details"):
            st.markdown("Below are the chunks evaluated by the LLM Reranker:")
            for idx, chunk in enumerate(resp.get("retrieved_chunks", [])):
                st.markdown(f"""
                <div class="trace-chunk">
                    <strong>Chunk {idx}:</strong> <code>{chunk['source_file']} (Page {chunk['page_number']})</code> | 
                    Rerank Relevance Score: <strong>{chunk['rerank_score']:.2f}</strong><br/>
                    <em>LLM Reranker Reasoning:</em> {chunk['rerank_reasoning']}<br/>
                    <div style="color: #94a3b8; margin-top: 4px;">Snippet: {chunk['text'][:250]}...</div>
                </div>
                """, unsafe_allow_html=True)


# -----------------
# TAB 2: CONTRADICTION DETECTOR
# -----------------
with tab_contradict:
    st.markdown("### Detect Policy Contradictions")
    st.caption("Select two policies and enter a topic (e.g. 'working hours' or 'leave carryover') to check for conflicts between them.")

    if not documents or len(documents) < 2:
        st.warning("You need at least 2 documents indexed in the vector store to perform contradiction analysis.")
    else:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            doc1 = st.selectbox("Select Document 1:", documents, index=0)
        with col_d2:
            doc2 = st.selectbox("Select Document 2 (different from Doc 1):", documents, index=min(1, len(documents)-1))
            
        topic_input = st.text_input("Enter Topic to Compare:", placeholder="e.g. working hours")

        if st.button("⚖️ Analyze for Conflicts"):
            if doc1 == doc2:
                st.error("Please select two different documents to compare.")
            elif not topic_input.strip():
                st.error("Please specify a topic.")
            else:
                with st.spinner("Retrieving local passages and performing contradiction audit..."):
                    result = None
                    error_msg = ""
                    
                    if not is_local:
                        try:
                            res = requests.post(f"{API_URL}/contradict", json={
                                "doc_id1": doc1,
                                "doc_id2": doc2,
                                "topic": topic_input
                            })
                            if res.status_code == 200:
                                result = res.json()
                            else:
                                error_msg = res.json().get("detail", "API Error")
                        except Exception as e:
                            error_msg = str(e)
                    else:
                        try:
                            result = st.session_state.local_engine.contradict(
                                doc_id1=doc1,
                                doc_id2=doc2,
                                topic=topic_input
                            )
                        except Exception as e:
                            error_msg = str(e)

                    if result:
                        st.markdown("---")
                        has_conflict = result["has_conflict"]
                        
                        # Apply CSS styles based on conflict status
                        card_class = "conflict-true" if has_conflict else "conflict-false"
                        status_label = "🚨 Direct Conflict Detected" if has_conflict else "✅ Policies Aligned / No Direct Conflict"
                        
                        st.markdown(f"""
                        <div class="contradiction-card {card_class}">
                            <h3 style="margin-top:0; color:{'#ef4444' if has_conflict else '#10b981'};">{status_label}</h3>
                            <strong>Summary:</strong> {result['conflict_summary']}<br/><br/>
                            <strong>Detailed Reasoning:</strong><br/>
                            {result['reasoning']}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("#### Supporting Quotes:")
                        col_q1, col_q2 = st.columns(2)
                        
                        with col_q1:
                            st.write(f"**From {doc1}:**")
                            q1_list = result.get("doc1_supporting_quotes", [])
                            if q1_list:
                                for q in q1_list:
                                    st.markdown(f"- *\"{q}\"*")
                            else:
                                st.caption("No explicit quotes found.")
                                
                        with col_q2:
                            st.write(f"**From {doc2}:**")
                            q2_list = result.get("doc2_supporting_quotes", [])
                            if q2_list:
                                for q in q2_list:
                                    st.markdown(f"- *\"{q}\"*")
                            else:
                                st.caption("No explicit quotes found.")
                    else:
                        st.error(f"Failed to check contradiction: {error_msg}")


# -----------------
# TAB 3: EVALUATION & LOGS
# -----------------
with tab_eval:
    st.markdown("### RAG Evaluation & Human Audit Logs")
    
    col_eval_btn, _ = st.columns([1, 3])
    with col_eval_btn:
        run_eval = st.button("📊 Run Retrieval Evaluation Set", type="secondary", use_container_width=True)

    if run_eval:
        with st.spinner("Running retrieval metrics (Top-5 search on 10 evaluation queries)..."):
            # Run the python run_eval.py script programmatically and load results
            # To ensure it runs in the current environment context, import and call
            try:
                from tests.run_eval import run_retrieval_evaluation
                run_retrieval_evaluation()
                
                # Read the results json file
                if os.path.exists("tests/eval_results.json"):
                    with open("tests/eval_results.json", "r", encoding="utf-8") as ef:
                        eval_data = json.load(ef)
                        
                    metrics = eval_data["metrics"]
                    
                    st.markdown("#### Retrieval Performance Metrics (Recall@K / MRR)")
                    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
                    m_c1.metric("Recall @ 1", f"{metrics['recall_at_1']:.1%}")
                    m_c2.metric("Recall @ 3", f"{metrics['recall_at_3']:.1%}")
                    m_c3.metric("Recall @ 5", f"{metrics['recall_at_5']:.1%}")
                    m_c4.metric("Mean Reciprocal Rank (MRR)", f"{metrics['mrr']:.4f}")
                    
                    st.markdown("#### Test Case Breakdown:")
                    st.table(eval_data["details"])
                else:
                    st.error("Evaluation completed but results file tests/eval_results.json was not found.")
            except Exception as e:
                st.error(f"Error running evaluation: {e}")
                
    st.markdown("---")
    st.markdown("### Operator Action Audit Log")
    st.caption("Logs of low-confidence answers reviewed or overridden by human operators (saved in `data/human_reviews.json`).")
    
    if os.path.exists(HUMAN_LOG_FILE):
        try:
            with open(HUMAN_LOG_FILE, "r", encoding="utf-8") as lf:
                logs = json.load(lf)
                
            if logs:
                for idx, log in enumerate(reversed(logs)):
                    with st.container():
                        st.markdown(f"#### Review Log #{len(logs)-idx} - {log['timestamp'][:19].replace('T', ' ')}")
                        st.markdown(f"**Query:** `{log['query']}`")
                        st.markdown(f"**Generated Answer:** {log['generated_answer']}")
                        st.markdown(f"**Action:** `{log['operator_action']}`")
                        st.markdown(f"**Final Displayed Answer:** {log['final_answer']}")
                        st.markdown(f"**Operator Notes:** {log['operator_notes']}")
                        st.markdown("-" * 40)
            else:
                st.info("No human reviews logged yet.")
        except Exception as e:
            st.error(f"Failed to load logs: {e}")
    else:
        st.info("No human reviews logged yet.")
