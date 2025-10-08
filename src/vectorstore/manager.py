import os
import re
import logging
from typing import List, Dict

from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings

from ..models import ArticleDraft
from ..utils.text import strip_html

logger = logging.getLogger(__name__)


class VectorStoreManager:
    def __init__(self, store_path: str):
        self.store_path = store_path
        self.embeddings = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')
        self.vector_store = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def add_article(self, article: ArticleDraft, article_id: str):
        try:
            text_content = self.extract_text_from_html(article.content_html)
            chunks = self.text_splitter.split_text(text_content)
            metadatas = [{
                'article_id': article_id,
                'title': article.title,
                'chunk_index': idx
            } for idx in range(len(chunks))]
            if self.vector_store is None:
                self.vector_store = FAISS.from_texts(chunks, self.embeddings, metadatas=metadatas)
            else:
                self.vector_store.add_texts(chunks, metadatas=metadatas)
            if not os.path.exists(self.store_path):
                os.makedirs(self.store_path)
            self.vector_store.save_local(self.store_path)
            logger.info(f"Vector store updated: added {len(chunks)} chunks for article_id={article_id}")
        except Exception as e:
            logger.error(f"Error adding article to vector store: {e}")

    def extract_text_from_html(self, html_content: str) -> str:
        """Use shared utils to strip HTML to text."""
        return strip_html(html_content)

    def find_similar_articles(self, query_text: str, k: int = 3) -> List[Dict]:
        if self.vector_store is None:
            try:
                self.vector_store = FAISS.load_local(
                    self.store_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                logger.warning(f"Vector store not available or failed to load: {e}")
                return []
        try:
            similar_docs = self.vector_store.similarity_search_with_score(query_text, k=k)
            results = []
            logger.info(f"Vector store search returned {len(similar_docs)} candidates for internal linking")
            for doc, score in similar_docs:
                try:
                    similarity = 1.0 / (1.0 + float(score))
                except Exception:
                    similarity = 0.0
                results.append({
                    'article_id': doc.metadata.get('article_id'),
                    'title': doc.metadata.get('title'),
                    'relevance_score': similarity,
                    'content_snippet': doc.page_content[:200]
                })
            return results
        except Exception as e:
            logger.error(f"Error finding similar articles: {e}")
            return []
