"""Streamlit front end.  Run (with the API already running):  streamlit run ui.py"""
import requests
import streamlit as st

API = "http://localhost:8000"

st.set_page_config(page_title="RAG Assistant", page_icon="📄")
st.title("📄 Multi-Document RAG Assistant")

with st.sidebar:
    st.header("Upload PDFs")
    files = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Ingest", disabled=not files):
        with st.spinner("Extracting, chunking and embedding..."):
            payload = [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]
            r = requests.post(f"{API}/upload", files=payload, timeout=600)
        if r.ok:
            for item in r.json()["ingested"]:
                st.success(f"{item['file']}: {item['pages']} pages "
                           f"({item['ocr_pages']} via OCR), {item['chunks']} chunks")
        else:
            st.error(r.text)

question = st.text_input("Ask a question about your documents")
if st.button("Ask", disabled=not question):
    with st.spinner("Thinking..."):
        r = requests.post(f"{API}/ask", json={"question": question}, timeout=300)
    if not r.ok:
        st.error(r.text)
    else:
        data = r.json()
        st.markdown(data["answer"])
        st.subheader("Source citations")
        for s in data["sources"]:
            label = f"[{s['id']}] {s['file']} — page {s['page']} (relevance {s['relevance']})"
            with st.expander(label):
                st.caption(f"Extracted via: {s['method']}")
                st.write(s["text"])
