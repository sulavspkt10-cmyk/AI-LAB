"""Document ingestion workspace."""

import streamlit as st

from document_loader import DocumentLoadError, SUPPORTED_TYPES, load_document


PREVIEW_LENGTH = 2000


def show_document_intelligence():
    st.title("Document Intelligence")
    upload = st.file_uploader("Upload a PDF or TXT file", type=SUPPORTED_TYPES)
    if upload is None:
        return
    try:
        document = load_document(upload.name, upload.getvalue())
    except DocumentLoadError as error:
        st.error(str(error))
        return

    st.text(f"Filename: {document.filename}")
    metrics = [("File size", f"{document.size_bytes:,} bytes")]
    if document.page_count is not None:
        metrics.append(("Pages", f"{document.page_count:,}"))
    metrics.extend([("Words", f"{document.word_count:,}"),
                    ("Characters", f"{document.character_count:,}")])
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value)

    st.subheader("Extracted text preview")
    if not document.text.strip():
        message = ("This PDF has no extractable text. Scanned pages may need OCR."
                   if document.pages else "This file contains only whitespace.")
        st.info(message)
        return
    st.code(document.text[:PREVIEW_LENGTH], language=None, wrap_lines=True)
    if document.character_count > PREVIEW_LENGTH:
        st.caption(f"Showing the first {PREVIEW_LENGTH:,} of {document.character_count:,} characters.")


show_document_intelligence()
