"""
Mini Proposal Assistant (practice version of the EIT project, Weeks 1-2)

Upload a PDF or Word RFP -> extract its text -> ask the LLM for requirements as JSON
-> show them in an editable table -> download the reviewed table as CSV.

Run it with:  streamlit run app.py
"""

import io
import json
import os

import docx               # python-docx: reads Word files
import pandas as pd
import pymupdf            # PyMuPDF: reads PDF files
import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------
st.set_page_config(page_title="Mini Proposal Assistant", layout="wide")
st.title("Mini Proposal Assistant")
st.caption("Practice build for the EIT Sprinternship: upload an RFP, pull out its requirements, review them.")

# ---------------------------------------------------------------
# API key: read it from the environment (a Codespaces secret),
# or let the user paste it in the sidebar. Never write it in code.
# ---------------------------------------------------------------
api_key = os.environ.get("OPENAI_API_KEY") or st.sidebar.text_input(
    "OpenAI API key", type="password", help="Starts with sk-. Not saved anywhere."
)
model = st.sidebar.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], help="gpt-4o-mini is much cheaper; fine for practice.")


# ---------------------------------------------------------------
# Step 1: extract text (Week 1 milestone)
# ---------------------------------------------------------------
def extract_text(uploaded_file) -> str:
    """Return all the text in an uploaded PDF or Word file."""
    data = uploaded_file.read()

    if uploaded_file.name.lower().endswith(".pdf"):
        pdf = pymupdf.open(stream=data, filetype="pdf")
        pages = []
        for page_number, page in enumerate(pdf, start=1):
            # Mark page numbers so the LLM can cite them as the "source"
            pages.append(f"[PAGE {page_number}]\n{page.get_text()}")
        return "\n\n".join(pages)

    if uploaded_file.name.lower().endswith(".docx"):
        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)

    return ""


# ---------------------------------------------------------------
# Step 2: ask the LLM for requirements as JSON (your Unit 1 pattern)
# ---------------------------------------------------------------
EXTRACTION_PROMPT = """You are a proposal analyst. Read the solicitation (RFP or SOW) below
and list every requirement the bidder must meet.

Return ONLY a JSON object with one key, "requirements", whose value is a list.
Each item in the list is an object with exactly these keys:

1. "requirement": the requirement in one clear sentence.
2. "category": exactly one of "Task", "Deliverable", "Staffing", "Qualification",
   "Date/Deadline", "Evaluation Criteria", "Compliance", or "Other".
3. "source": where it appears, e.g. "Section 3.2, page 14". Use the [PAGE n] markers.
4. "quote": a short exact quote from the document that shows the requirement.

Rules:
1. Only list requirements that are actually in the document. Do not guess or invent.
2. If the section number or page is unclear, write what you can and add "(unclear)".
3. One requirement per item. Split sentences that contain several requirements.
4. Output only the JSON, with no extra text.

Solicitation text:
{document_text}
"""

MAX_CHARS = 100_000  # keep long RFPs within the model's limit (and your budget)


def find_requirements(document_text: str) -> list[dict]:
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(document_text=document_text[:MAX_CHARS])}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    parsed = json.loads(response.choices[0].message.content)
    return parsed.get("requirements", [])


# ---------------------------------------------------------------
# The app's screens
# ---------------------------------------------------------------
uploaded = st.file_uploader("Upload an RFP or SOW", type=["pdf", "docx"])

if uploaded:
    text = extract_text(uploaded)
    st.success(f"Extracted {len(text):,} characters from {uploaded.name}")
    if len(text) > MAX_CHARS:
        st.warning(f"Long document: only the first {MAX_CHARS:,} characters will be sent to the LLM.")

    with st.expander("Show extracted text"):
        st.text(text[:5000] + ("\n\n... (truncated preview)" if len(text) > 5000 else ""))

    if st.button("Find requirements", type="primary", disabled=not api_key):
        with st.spinner("Asking the LLM..."):
            try:
                rows = find_requirements(text)
            except Exception as error:  # show the problem instead of crashing
                st.error(f"Something went wrong: {error}")
                rows = []
        # Add the review columns a human will fill in (Week 3: human-in-the-loop)
        for row in rows:
            row["evidence"] = ""        # Week 2: RAG over SharePoint will fill this
            row["status"] = "Not reviewed"
        st.session_state["matrix"] = pd.DataFrame(rows)

    if not api_key:
        st.info("Add your OpenAI API key in the sidebar to run the extraction.")

# ---------------------------------------------------------------
# Step 3: editable requirements matrix (human review)
# ---------------------------------------------------------------
if "matrix" in st.session_state and not st.session_state["matrix"].empty:
    st.subheader(f"Requirements matrix ({len(st.session_state['matrix'])} rows)")
    st.caption("Click any cell to edit. Add or delete rows at the bottom of the table.")

    edited = st.data_editor(
        st.session_state["matrix"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "status": st.column_config.SelectboxColumn(
                "status", options=["Not reviewed", "Met", "Partial", "Gap"]
            ),
        },
    )

    st.download_button(
        "Download reviewed matrix (CSV)",
        edited.to_csv(index=False),
        file_name="requirements_matrix.csv",
        mime="text/csv",
    )
