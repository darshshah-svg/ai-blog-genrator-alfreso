import re
import logging
from typing import List, Dict

from ..models import ArticleDraft, InternalLink
from ..config import Config
from ..utils.text import slugify

logger = logging.getLogger(__name__)


class InternalLinkingService:
    def __init__(self, csv_manager, vector_store):
        self.csv_manager = csv_manager
        self.vector_store = vector_store

    def add_internal_links(self, article: ArticleDraft) -> ArticleDraft:
        text_content = re.sub(r'<[^>]+>', ' ', article.content_html)
        similar_articles = self.vector_store.find_similar_articles(text_content, k=8)
        logger.info(f"Internal linking: got {len(similar_articles)} similar candidates")
        if not similar_articles:
            return article
        all_articles = self.csv_manager.get_all_articles()
        logger.info(f"Internal linking: CSV has {len(all_articles)} saved articles")
        article_lookup = {art['article_id']: art for art in all_articles}
        internal_links: List[InternalLink] = []
        matched = 0
        for similar in similar_articles[:3]:
            article_id = (similar.get('article_id') or '').strip()
            if article_id and article_id in article_lookup:
                target_article = article_lookup[article_id]
                anchor_text = self._generate_anchor_text(target_article, similar)
                internal_links.append(InternalLink(
                    anchor_text=anchor_text,
                    target_url=target_article['url'],
                    relevance_score=similar['relevance_score']
                ))
                matched += 1
        logger.info(f"Internal linking: matched {matched} candidates against CSV by article_id")
        if matched == 0 and similar_articles:
            title_lookup = {art['title'].lower(): art for art in all_articles}
            for similar in similar_articles[:3]:
                title = (similar.get('title') or '').strip().lower()
                if title and title in title_lookup:
                    target_article = title_lookup[title]
                    anchor_text = self._generate_anchor_text(target_article, similar)
                    internal_links.append(InternalLink(
                        anchor_text=anchor_text,
                        target_url=target_article['url'],
                        relevance_score=similar['relevance_score']
                    ))
            logger.info(f"Internal linking: after title fallback, link count={len(internal_links)}")
        if not internal_links and similar_articles and len(all_articles) == 0:
            synthesized = 0
            for similar in similar_articles[:2]:
                title = (similar.get('title') or '').strip()
                if not title:
                    continue
                slug = slugify(title, max_length=50)
                target_url = f"https://example-catering.com/blog/{slug}"
                anchor_text = self._generate_anchor_text({'title': title}, similar)
                internal_links.append(InternalLink(
                    anchor_text=anchor_text,
                    target_url=target_url,
                    relevance_score=similar['relevance_score']
                ))
                synthesized += 1
            logger.info(f"Internal linking: CSV empty; synthesized {synthesized} link(s) from titles")
        if internal_links:
            article.content_html = self._insert_links_into_content(article.content_html, internal_links)
            article.internal_links = internal_links
        return article

    def _generate_anchor_text(self, target_article: Dict, similarity_info: Dict) -> str:
        title = target_article['title']
        catering_terms = []
        for keyword in Config.PRIMARY_KEYWORDS:
            if keyword.lower() in title.lower():
                catering_terms.append(keyword.lower())
        if catering_terms:
            return f"{catering_terms[0]} in Ahmedabad"
        else:
            return title[:50] + "..." if len(title) > 50 else title

    def _insert_links_into_content(self, content: str, links: List[InternalLink]) -> str:
        para_pattern = re.compile(r'(<p[^>]*>.*?</p>)', re.IGNORECASE | re.DOTALL)
        paragraphs = para_pattern.split(content)
        link_inserted = 0
        for i, para in enumerate(paragraphs):
            if '<p' in para and link_inserted < len(links):
                link = links[link_inserted]
                link_html = f' <a href="{link.target_url}" title="{link.anchor_text}">{link.anchor_text}</a>'
                if '</p>' in para:
                    paragraphs[i] = para.replace('</p>', f'{link_html}.</p>')
                    link_inserted += 1
        if link_inserted == 0 and links:
            tail = "\n" + " ".join([f'<a href="{l.target_url}" title="{l.anchor_text}">{l.anchor_text}</a>' for l in links])
            return content + tail
        return ''.join(paragraphs)
