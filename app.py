import streamlit as st
import sys
from pathlib import Path

# Add parent directory to path to locate agent.py seamlessly
sys.path.append(str(Path(__file__).parent))

from agent import RAGAgent

# ── Page Configuration 
st.set_page_config(page_title="RAG Document Agent", layout="wide")

# ── Custom CSS Styles (Off-White Theme & Orange Accents)
st.markdown(
    """
    <style>
    /* Main background color tuning (Off-white) */
    .stApp {
        background-color: #F9F8F6;
    }
    
    /* Centralizing the main workspace container */
    .block-container {
        max-width: 800px;
        padding-top: 5rem;
        padding-bottom: 5rem;
        margin: 0 auto;
    }
    
    /* Title text matching Claude's signature warm orange color */
    h1 {
        text-align: center;
        color: #D96B27;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .subtitle-text {
        text-align: center;
        color: #706B64;
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        margin-bottom: 3rem;
    }
    
    /* Input query section adjustments */
    div[data-baseweb="input"] {
        border-radius: 8px;
        border: 1px solid #E6E1DA !important;
        background-color: #FFFFFF !important;
    }
    
    div[data-baseweb="input"]:focus-within {
        border-color: #D96B27 !important;
        box-shadow: 0 0 0 1px #D96B27 !important;
    }
    
    /* Fixed Search Button Layout and Styling */
    .stButton > button {
        width: 100%;
        background-color: #D96B27 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.2rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        transition: background-color 0.2s ease;
    }
    
    .stButton > button:hover {
        background-color: #B8561B !important;
        color: #FFFFFF !important;
    }
    
    /* Clean text response containers */
    .answer-header {
        color: #2D2926;
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 2.5rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #E6E1DA;
        padding-bottom: 0.5rem;
    }
    
    .source-header {
        color: #706B64;
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 0.5rem;
    }
    
    .source-tag {
        background-color: #EFECE6;
        color: #4A4641;
        padding: 0.3rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-family: monospace;
        display: inline-block;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── State Initialization 
if "agent" not in st.session_state:
    st.session_state.agent = RAGAgent()

# ── Main UI Layout
st.markdown("<h1>RAG Document Agent</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Query your documents with production-grade retrieval</p>", unsafe_allow_html=True)

# Centralized single form layout block
query = st.text_input(
    label="Ask a question about your documents:",
    placeholder="e.g., What are the names of SAST Tools",
    label_visibility="collapsed"
)

# Expanded the button column width from 1.5 to 2.2 to allow text to layout beautifully
col_left, col_btn, col_right = st.columns([3.9, 2.2, 3.9])

with col_btn:
    submit_clicked = st.button("Search")

if submit_clicked:
    if query:
        with st.spinner("Retrieving contextual references..."):
            answer, sources = st.session_state.agent.query(query)
        
        # Displaying centered aesthetic response layout
        st.markdown("<div class='answer-header'>Answer</div>", unsafe_allow_html=True)
        st.write(answer)
        
        # Fixed layout route using a clean token check to manage the UI state
        if "don't have enough information" in answer.lower():
            st.info("The local vector database was thoroughly evaluated, but the indexed text collections do not contain specific structural evidence to address this inquiry.")
        elif sources:
            st.markdown("<div class='source-header'>Sources</div>", unsafe_allow_html=True)
            for source in sources:
                st.markdown(f"<span class='source-tag'>{source}</span>", unsafe_allow_html=True)
    else:
        st.warning("Please enter a technical search query first.")


# ── Footer Feature Overview Grid 
st.markdown("<br><br><br><hr style='border: 0; border-top: 1px solid #E6E1DA;'>", unsafe_allow_html=True)
f_col1, f_col2, f_col3 = st.columns(3)

with f_col1:
    st.markdown("<p style='color:#706B64; font-size:0.9rem; text-align:center;'>Dynamic Multi-Query Transformation</p>", unsafe_allow_html=True)
with f_col2:
    st.markdown("<p style='color:#706B64; font-size:0.9rem; text-align:center;'>FlashRank Dual-Stage Reranking</p>", unsafe_allow_html=True)
with f_col3:
    st.markdown("<p style='color:#706B64; font-size:0.9rem; text-align:center;'>Semantic Chunk Ingestion Optimization</p>", unsafe_allow_html=True)