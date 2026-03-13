import streamlit as st
import os

from rag_pipeline import create_vector_store, create_rag_chain


st.title("📄 AI Document Assistant")


if "qa" not in st.session_state:
    st.session_state.qa = None


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)


if uploaded_file:

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    if st.button("Process Document"):

        with st.spinner("Processing PDF..."):

            vectorstore = create_vector_store("temp.pdf")

            qa_chain = create_rag_chain(vectorstore)

            st.session_state.qa = qa_chain

        st.success("Document Ready!")


question = st.text_input("Ask a question about the document")


if question and st.session_state.qa:

    result = st.session_state.qa.invoke(
        {"input": question}
    )

    st.subheader("Answer")

    st.write(result["answer"])

    st.subheader("Source")

    for doc in result["context"]:
        st.write(doc.page_content[:300])
