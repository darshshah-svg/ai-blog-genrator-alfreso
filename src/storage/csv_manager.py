import os
import csv
import hashlib
import logging
from typing import List

from ..config import Config
from ..models import ArticleDraft

logger = logging.getLogger(__name__)


class CSVManager:
    def __init__(self, csv_path: str = Config.CSV_PATH):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['article_id', 'title', 'url', 'short_description', 'keywords'])

    def save_article(self, article: ArticleDraft, short_description: str) -> str:
        article_id = hashlib.md5(article.title.encode()).hexdigest()[:8]
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                article_id,
                article.title,
                article.metadata.canonical_url,
                short_description,
                ','.join(article.metadata.keywords)
            ])
        logger.info(f"Article saved to CSV: {article.title} (ID: {article_id})")
        return article_id

    def get_all_articles(self):
        articles = []
        if os.path.exists(self.csv_path):
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    title = row.get('title', '') or row.get('Title', '') or row.get('1', '')
                    url = row.get('url', '') or row.get('URL', '') or row.get('2', '')
                    description = row.get('short_description', '') or row.get('description', '') or row.get('3', '')
                    keywords = row.get('keywords', '') or row.get('Keywords', '') or row.get('4', '')
                    if title:
                        articles.append({
                            'article_id': row.get('article_id', '') or row.get('0', ''),
                            'title': title.strip('"'),
                            'url': url.strip('"'),
                            'short_description': description.strip('"'),
                            'keywords': keywords.strip('"').split(',') if keywords else []
                        })
        return articles
