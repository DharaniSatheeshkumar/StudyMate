import streamlit as st
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import tempfile
import os
from typing import List, Dict, Tuple
import pickle
import re


class PDFProcessor:
    """Handles PDF text extraction and preprocessing"""

    def __init__(self):
        self.chunk_size = 1000
        self.chunk_overlap = 200

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using PyMuPDF"""
        doc = fitz.open(pdf_path)
        text = ""

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += page.get_text()

        doc.close()
        return text

    def clean_text(self, text: str) -> str:
        """Clean and preprocess extracted text"""
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        return text.strip()

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []

        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk = ' '.join(words[i:i + self.chunk_size])
            if len(chunk.strip()) > 50:  # Only include meaningful chunks
                chunks.append(chunk)

        return chunks


class SemanticSearchEngine:
    """Handles embedding generation and FAISS indexing for semantic search"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []
        self.embeddings = None

    def build_index(self, text_chunks: List[str]):
        """Build FAISS index from text chunks"""
        self.chunks = text_chunks

        # Generate embeddings
        self.embeddings = self.embedding_model.encode(text_chunks, show_progress_bar=True)

        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """Search for most relevant chunks"""
        if self.index is None:
            return []

        # Encode query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results


class LLMAnswerGenerator:
    """Handles answer generation using vLLM"""

    def __init__(self, model_name: str = "neuralmagic/granite-3.1-8b-instruct-quantized.w8a8"):
        self.model_name = model_name
        self.max_model_len = 4096
        self.tp_size = 1

        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=self.tp_size,
            max_model_len=self.max_model_len,
            trust_remote_code=True
        )

        # Sampling parameters
        self.sampling_params = SamplingParams(
            temperature=0.3,
            max_tokens=512,
            stop_token_ids=[self.tokenizer.eos_token_id]
        )

    def generate_answer(self, question: str, context_chunks: List[Tuple[str, float]]) -> str:
        """Generate answer based on question and retrieved context"""

        # Prepare context from retrieved chunks
        context = "\n\n".join([chunk for chunk, _ in context_chunks[:3]])  # Use top 3 chunks

        # Create prompt
        prompt = self._create_prompt(question, context)

        # Prepare messages for chat template
        messages = [{"role": "user", "content": prompt}]

        # Apply chat template
        prompt_token_ids = [self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)]

        # Generate response
        outputs = self.llm.generate(prompt_token_ids=prompt_token_ids, sampling_params=self.sampling_params)
        generated_text = outputs[0].outputs[0].text

        return generated_text.strip()

    def _create_prompt(self, question: str, context: str) -> str:
        """Create a well-structured prompt for the LLM"""
        prompt = f"""You are an AI assistant that helps students understand academic content. Based on the provided context from academic documents, answer the student's question accurately and comprehensively.

Context from Academic Documents:
{context}

Student Question: {question}

Instructions:
1. Answer based strictly on the provided context
2. If the context doesn't contain enough information, state this clearly
3. Provide detailed explanations when possible
4. Use academic language appropriate for students
5. If relevant, mention specific concepts or theories from the context

Answer:"""
        return prompt


class DocumentQASystem:
    """Main system that orchestrates all components"""

    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.search_engine = SemanticSearchEngine()
        self.answer_generator = None  # Initialize lazily due to model loading time
        self.documents_processed = False

    def initialize_llm(self):
        """Initialize LLM (called when needed)"""
        if self.answer_generator is None:
            with st.spinner("Loading language model... This may take a few minutes."):
                self.answer_generator = LLMAnswerGenerator()

    def process_documents(self, pdf_files) -> bool:
        """Process uploaded PDF documents"""
        try:
            all_chunks = []

            for pdf_file in pdf_files:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(pdf_file.getvalue())
                    tmp_path = tmp_file.name

                # Extract text
                text = self.pdf_processor.extract_text_from_pdf(tmp_path)
                cleaned_text = self.pdf_processor.clean_text(text)
                chunks = self.pdf_processor.chunk_text(cleaned_text)
                all_chunks.extend(chunks)

                # Clean up temporary file
                os.unlink(tmp_path)

            if not all_chunks:
                st.error("No text could be extracted from the uploaded PDFs.")
                return False

            # Build search index
            with st.spinner("Building search index..."):
                self.search_engine.build_index(all_chunks)

            self.documents_processed = True
            return True

        except Exception as e:
            st.error(f"Error processing documents: {str(e)}")
            return False

    def answer_question(self, question: str) -> Dict:
        """Answer a question based on processed documents"""
        if not self.documents_processed:
            return {"error": "No documents have been processed yet."}

        try:
            # Initialize LLM if needed
            self.initialize_llm()

            # Search for relevant chunks
            with st.spinner("Searching for relevant content..."):
                relevant_chunks = self.search_engine.search(question, k=5)

            if not relevant_chunks:
                return {"error": "No relevant content found for your question."}

            # Generate answer
            with st.spinner("Generating answer..."):
                answer = self.answer_generator.generate_answer(question, relevant_chunks)

            return {
                "answer": answer,
                "relevant_chunks": relevant_chunks[:3],  # Return top 3 for display
                "confidence_scores": [score for _, score in relevant_chunks[:3]]
            }

        except Exception as e:
            return {"error": f"Error generating answer: {str(e)}"}


def main():
    """Streamlit main application"""

    st.set_page_config(
        page_title="Academic PDF Q&A System",
        page_icon="📚",
        layout="wide"
    )

    st.title("📚 Academic PDF Q&A System")
    st.markdown("Upload your academic PDFs and ask questions to get contextual answers!")

    # Initialize session state
    if 'qa_system' not in st.session_state:
        st.session_state.qa_system = DocumentQASystem()

    # Sidebar for document upload
    with st.sidebar:
        st.header("📄 Document Upload")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True,
            help="Upload one or more academic PDF documents"
        )

        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                success = st.session_state.qa_system.process_documents(uploaded_files)
                if success:
                    st.success(f"Successfully processed {len(uploaded_files)} documents!")
                    st.session_state.documents_ready = True
                else:
                    st.session_state.documents_ready = False

        # Display processing status
        if hasattr(st.session_state, 'documents_ready') and st.session_state.documents_ready:
            st.success("✅ Documents are ready for Q&A")
        elif uploaded_files:
            st.warning("⏳ Click 'Process Documents' to start")
        else:
            st.info("🔼 Upload PDF documents to begin")

    # Main area for Q&A
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("🤔 Ask Your Question")

        # Question input
        question = st.text_area(
            "Enter your question about the uploaded documents:",
            height=100,
            placeholder="e.g., What are the main concepts discussed in chapter 3?"
        )

        # Ask button
        if st.button("Get Answer", type="primary", disabled=not question):
            if not hasattr(st.session_state, 'documents_ready') or not st.session_state.documents_ready:
                st.error("Please upload and process documents first!")
            else:
                result = st.session_state.qa_system.answer_question(question)

                if "error" in result:
                    st.error(result["error"])
                else:
                    # Display answer
                    st.subheader("📝 Answer")
                    st.write(result["answer"])

                    # Display relevant chunks in expander
                    with st.expander("📖 Source Content (Click to expand)"):
                        for i, (chunk, score) in enumerate(zip(result["relevant_chunks"], result["confidence_scores"])):
                            st.markdown(f"**Relevant Passage {i + 1}** (Relevance: {score:.3f})")
                            st.markdown(f"_{chunk[0][:500]}..._")
                            st.markdown("---")

    with col2:
        st.header("ℹ️ System Info")

        # System statistics
        if hasattr(st.session_state, 'documents_ready') and st.session_state.documents_ready:
            qa_system = st.session_state.qa_system

            st.metric(
                "Documents Processed",
                len(uploaded_files) if uploaded_files else 0
            )

            st.metric(
                "Text Chunks",
                len(qa_system.search_engine.chunks)
            )

            st.success("System Status: Ready")
        else:
            st.info("System Status: Waiting for documents")

        # Usage instructions
        with st.expander("📋 How to Use"):
            st.markdown("""
            1. **Upload PDFs**: Use the sidebar to upload your academic documents
            2. **Process**: Click 'Process Documents' to prepare them for Q&A
            3. **Ask Questions**: Type your question in natural language
            4. **Get Answers**: Receive contextual answers based on your documents
            5. **Review Sources**: Check the relevant passages used for the answer
            """)

        # Model information
        with st.expander("🔧 Technical Details"):
            st.markdown("""
            - **Text Extraction**: PyMuPDF
            - **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
            - **Search**: FAISS vector database
            - **LLM**: Granite 3.1 8B Instruct (Quantized)
            - **Framework**: vLLM for efficient inference
            """)


if __name__ == "__main__":
    main()