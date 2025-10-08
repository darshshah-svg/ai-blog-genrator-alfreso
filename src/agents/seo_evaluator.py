import re
import logging
from typing import List

from ..config import Config
from ..models import ArticleDraft, SEOMetric, SEOReport

logger = logging.getLogger(__name__)


class SEOEvaluatorAgent:
    def __init__(self):
        self.scoring_weights = {
            'title_meta_optimization': 15,
            'keyword_integration': 25,
            'service_location_keywords': 20,
            'heading_structure': 10,
            'word_count': 10,
            'readability_engagement': 10,
            'faq_section': 5,
            'internal_linking': 5
        }

    def evaluate_article(self, article: ArticleDraft, iteration_number: int = 1) -> SEOReport:
        metrics: List[SEOMetric] = []
        title_score = self._evaluate_title_meta(article)
        metrics.append(SEOMetric(
            name="Title/Meta Optimization",
            score=title_score,
            weight=self.scoring_weights['title_meta_optimization'],
            max_score=self.scoring_weights['title_meta_optimization'],
            feedback=self._get_title_meta_feedback(article, title_score)
        ))
        keyword_score = self._evaluate_keyword_integration(article)
        metrics.append(SEOMetric(
            name="Keyword Integration",
            score=keyword_score,
            weight=self.scoring_weights['keyword_integration'],
            max_score=self.scoring_weights['keyword_integration'],
            feedback=self._get_keyword_feedback(article, keyword_score)
        ))
        location_score = self._evaluate_location_keywords(article)
        metrics.append(SEOMetric(
            name="Service + Location Keywords",
            score=location_score,
            weight=self.scoring_weights['service_location_keywords'],
            max_score=self.scoring_weights['service_location_keywords'],
            feedback=self._get_location_feedback(article, location_score)
        ))
        heading_score = self._evaluate_heading_structure(article)
        metrics.append(SEOMetric(
            name="Heading Structure",
            score=heading_score,
            weight=self.scoring_weights['heading_structure'],
            max_score=self.scoring_weights['heading_structure'],
            feedback=self._get_heading_feedback(article, heading_score)
        ))
        word_count_score = self._evaluate_word_count(article)
        metrics.append(SEOMetric(
            name="Word Count",
            score=word_count_score,
            weight=self.scoring_weights['word_count'],
            max_score=self.scoring_weights['word_count'],
            feedback=self._get_word_count_feedback(article, word_count_score)
        ))
        readability_score = self._evaluate_readability(article)
        metrics.append(SEOMetric(
            name="Readability & Engagement",
            score=readability_score,
            weight=self.scoring_weights['readability_engagement'],
            max_score=self.scoring_weights['readability_engagement'],
            feedback=self._get_readability_feedback(article, readability_score)
        ))
        faq_score = self._evaluate_faq_section(article)
        metrics.append(SEOMetric(
            name="FAQ Section",
            score=faq_score,
            weight=self.scoring_weights['faq_section'],
            max_score=self.scoring_weights['faq_section'],
            feedback=self._get_faq_feedback(article, faq_score)
        ))
        internal_link_score = self._evaluate_internal_links(article)
        metrics.append(SEOMetric(
            name="Internal Linking",
            score=internal_link_score,
            weight=self.scoring_weights['internal_linking'],
            max_score=self.scoring_weights['internal_linking'],
            feedback=self._get_internal_link_feedback(article, internal_link_score)
        ))
        overall_score = sum(metric.score for metric in metrics)
        passed = overall_score >= Config.SEO_THRESHOLD
        improvement_suggestions: List[str] = []
        for metric in metrics:
            if metric.score < metric.max_score * 0.8:
                improvement_suggestions.append(metric.feedback)
        return SEOReport(
            overall_score=overall_score,
            metrics=metrics,
            passed=passed,
            improvement_suggestions=improvement_suggestions,
            iteration_number=iteration_number
        )

    def _evaluate_title_meta(self, article: ArticleDraft) -> int:
        score = 0
        meta = article.metadata
        if len(meta.title) <= 60:
            score += 3
        if len(meta.description) <= 156:
            score += 3
        title_lower = meta.title.lower()
        if any(keyword.lower() in title_lower for keyword in Config.PRIMARY_KEYWORDS[:5]):
            score += 4
        if "ahmedabad" in title_lower or "ahmedabad" in meta.description.lower():
            score += 3
        if len(meta.url_slug) <= 60 and "-" in meta.url_slug:
            score += 2
        return score

    def _evaluate_keyword_integration(self, article: ArticleDraft) -> int:
        score = 0
        content_lower = article.content_html.lower()
        primary_keywords_found = sum(1 for keyword in Config.PRIMARY_KEYWORDS if keyword.lower() in content_lower)
        score += min(12, primary_keywords_found * 2)
        total_words = article.word_count
        if total_words > 0:
            keyword_occurrences = sum(content_lower.count(kw.lower()) for kw in Config.PRIMARY_KEYWORDS)
            density = (keyword_occurrences / total_words) * 100
            if 1 <= density <= 3:
                score += 7
            elif density > 0:
                score += 3
        stuffing_penalty = 0
        for keyword in Config.PRIMARY_KEYWORDS:
            occurrences = content_lower.count(keyword.lower())
            if occurrences > 5:
                stuffing_penalty += 1
        if stuffing_penalty == 0:
            score += 6
        elif stuffing_penalty <= 2:
            score += 3
        return min(25, score)

    def _evaluate_location_keywords(self, article: ArticleDraft) -> int:
        score = 0
        content_lower = article.content_html.lower()
        ahmedabad_count = content_lower.count("ahmedabad")
        if ahmedabad_count >= 3:
            score += 8
        elif ahmedabad_count >= 2:
            score += 6
        elif ahmedabad_count >= 1:
            score += 4
        service_location_phrases = [
            "catering services in ahmedabad",
            "caterers in ahmedabad",
            "wedding catering ahmedabad",
            "corporate catering ahmedabad"
        ]
        score += min(7, sum(1 for phrase in service_location_phrases if phrase in content_lower) * 2)
        event_location_found = 0
        for event in Config.EVENT_KEYWORDS[:3]:
            if f"{event.lower()}" in content_lower and "ahmedabad" in content_lower:
                event_location_found += 1
        score += min(5, event_location_found * 2)
        return min(20, score)

    def _evaluate_heading_structure(self, article: ArticleDraft) -> int:
        score = 0
        content = article.content_html
        if '<h1' in content:
            score += 2
        h2_count = content.count('<h2')
        if h2_count >= 3:
            score += 4
        elif h2_count >= 2:
            score += 3
        elif h2_count >= 1:
            score += 2
        h3_count = content.count('<h3')
        if h3_count >= 2:
            score += 2
        elif h3_count >= 1:
            score += 1
        heading_content = "".join(m.group(1).lower() + " " for m in re.finditer(r'<h[1-6][^>]*>(.*?)</h[1-6]>', content, re.IGNORECASE))
        if any(kw.lower() in heading_content for kw in Config.PRIMARY_KEYWORDS[:5]):
            score += 2
        return min(10, score)

    def _evaluate_word_count(self, article: ArticleDraft) -> int:
        wc = article.word_count
        if Config.MIN_WORD_COUNT <= wc <= Config.MAX_WORD_COUNT:
            return 10
        elif wc >= Config.MIN_WORD_COUNT * 0.9:
            return 8
        elif wc >= Config.MIN_WORD_COUNT * 0.8:
            return 6
        elif wc >= Config.MIN_WORD_COUNT * 0.7:
            return 4
        else:
            return 2

    def _evaluate_readability(self, article: ArticleDraft) -> int:
        score = 0
        content = article.content_html
        text_content = re.sub(r'<[^>]+>', ' ', content)
        paragraphs = content.count('<p>')
        if paragraphs >= 5:
            score += 3
        elif paragraphs >= 3:
            score += 2
        elif paragraphs >= 1:
            score += 1
        if '<ul>' in content or '<ol>' in content:
            score += 2
        sentences = re.split(r'[.!?]+', text_content)
        valid = [s for s in sentences if s.strip()]
        if valid:
            avg_len = sum(len(s.split()) for s in valid) / len(valid)
            if 12 <= avg_len <= 22:
                score += 3
            elif 10 <= avg_len <= 25:
                score += 2
            else:
                score += 1
        engagement_indicators = ['call', 'contact', 'book', 'discover', 'experience', 'premium', 'luxury']
        found = sum(1 for indicator in engagement_indicators if indicator in text_content.lower())
        if found >= 3:
            score += 2
        elif found >= 1:
            score += 1
        return min(10, score)

    def _evaluate_faq_section(self, article: ArticleDraft) -> int:
        faq_content = article.faq_section.lower()
        if not faq_content or len(faq_content.strip()) < 50:
            return 0
        score = 0
        if 'faq' in faq_content or 'question' in faq_content:
            score += 2
        question_count = faq_content.count('?')
        if question_count >= 3:
            score += 2
        elif question_count >= 1:
            score += 1
        if any(term in faq_content for term in ['catering', 'event', 'wedding', 'menu', 'ahmedabad']):
            score += 1
        return min(5, score)

    def _evaluate_internal_links(self, article: ArticleDraft) -> int:
        links = article.internal_links
        if len(links) >= 2:
            return 5
        elif len(links) >= 1:
            return 3
        else:
            return 0

    # feedback strings
    def _get_title_meta_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 12:
            return "Excellent title and meta optimization"
        elif score >= 9:
            return "Good title/meta, consider adding more location keywords"
        else:
            return "Improve title length, add primary keywords, and include 'Ahmedabad' in title or description"

    def _get_keyword_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 20:
            return "Excellent keyword integration"
        elif score >= 15:
            return "Good keyword usage, ensure natural integration"
        else:
            return "Add more primary keywords naturally throughout content, avoid keyword stuffing"

    def _get_location_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 16:
            return "Excellent location keyword coverage"
        elif score >= 12:
            return "Good location targeting, add more service-location combinations"
        else:
            return "Include more 'Ahmedabad' mentions and service-location keyword combinations"

    def _get_heading_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 8:
            return "Good heading structure"
        else:
            return "Add more H2/H3 headings with keywords, ensure proper hierarchy"

    def _get_word_count_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 8:
            return "Appropriate word count"
        else:
            return f"Current word count: {article.word_count}. Target: {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT} words"

    def _get_readability_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 8:
            return "Good readability and engagement"
        else:
            return "Improve paragraph structure, add lists, and include more engaging language"

    def _get_faq_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 4:
            return "Good FAQ section"
        else:
            return "Add comprehensive FAQ section with catering-related questions"

    def _get_internal_link_feedback(self, article: ArticleDraft, score: int) -> str:
        if score >= 4:
            return "Good internal linking"
        else:
            return "Add 1-2 relevant internal links with keyword-rich anchor text"
