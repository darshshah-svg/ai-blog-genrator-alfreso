import os
import re
import json
import logging
from typing import List, Dict, Optional

import litellm

from ..config import Config
from ..models import ArticleDraft, Metadata

logger = logging.getLogger(__name__)


class ContentGeneratorAgent:
    def __init__(self, model_name: str = Config.MODEL_NAME):
        self.model_name = model_name
        litellm.set_verbose = False

    # ----- helpers for sanitization -----
    def _sanitize_offering_line(self, line: str) -> Optional[str]:
        if not line:
            return None
        raw = line.strip()
        if not raw:
            return None
        raw = re.sub(r"^[\-\d\.)\s]+", "", raw)
        raw = re.sub(r"(rs\.?|inr|usd|\$|₹)\s*[\d,]+(?:\s*/-)?", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"[\d,]+(?:\s*/-)?", "", raw)
        raw = re.sub(r"\b(package|pkg|silver|gold|platinum|diamond|basic|standard|premium|deluxe)\b", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\b(price|pricing|cost|rate|charges|fees|per person|pp)\b", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s+", " ", raw).strip(" -:•.\t\n\r")
        if len(raw) < 3:
            return None
        return raw

    def _load_event_offerings(self) -> str:
        try:
            with open(Config.EVENT_PACKAGES_PATH, 'r') as f:
                lines = f.read().splitlines()
        except Exception as e:
            logger.warning(f"Event packages file not found or unreadable: {e}")
            return "No event packages details available."
        offerings, seen = [], set()
        for ln in lines:
            item = self._sanitize_offering_line(ln)
            if item and item.lower() not in seen:
                seen.add(item.lower())
                offerings.append(item)
        return ", ".join(offerings[:100]) if offerings else "No event packages details available."

    def _strip_price_info(self, text: str) -> str:
        if not text:
            return text
        cleaned = text
        cleaned = re.sub(r"(rs\.?|inr|usd|usd\.|\$|₹)\s*[\d,]+(?:\s*/-)?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"[\d]{1,3}(?:,[\d]{2,3})+(?:\s*/-)?", "", cleaned)
        cleaned = re.sub(r"\b[\d]+\s*(?:per\s*person|pp)\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(price|pricing|cost|rate|charges|fees)\b[:\s]*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bpackage(s)?\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _strip_json_ld(self, text: str) -> str:
        if not text:
            return text
        cleaned = text
        cleaned = re.sub(r"<script[^>]*type=\"application/ld\+json\"[^>]*>.*?</script>", "", cleaned, flags=re.DOTALL|re.IGNORECASE)
        cleaned = re.sub(r"<JSON_LD_SCHEMA>.*?</JSON_LD_SCHEMA>", "", cleaned, flags=re.DOTALL|re.IGNORECASE)
        cleaned = re.sub(r"```[a-zA-Z]*\s*\{[\s\S]*?\}\s*```", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    # ----- title + description -----
    def generate_titles(self, num: int = 100) -> List[str]:
        keywords_str = ", ".join(Config.PRIMARY_KEYWORDS + Config.LOCATION_KEYWORDS + Config.EVENT_KEYWORDS)
        event_packages = self._load_event_offerings()
        reference_examples = """
Reference Title Examples (style: keyword-rich, natural, long-tail, intent-based):
- Top Wedding Catering Trends Every Couple Must Know
- How to Choose the Right Caterer for Your Dream Wedding
- How Corporate Event Catering Can Impress Clients & Teams
- Birthday Party Catering: From Kids’ Celebrations to Milestone Events
- What Defines Luxury Catering in 2025?
"""
        prompt = f"""
Generate {num} unique, SEO-optimized blog title ideas for a premium catering business in Ahmedabad.
Use these keywords as inspiration: {keywords_str}
Incorporate details ONLY from these offerings/varieties (no prices or package names): {event_packages}
CRITICAL: Do NOT mention any prices, amounts, discounts, per-person rates, or package names in the titles.
Follow the reference examples style: {reference_examples}
Titles should be 50-60 characters, target local searches, be varied across categories.
Output as numbered list:
1. Title 1
2. Title 2
..."""
        try:
            os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY
            response = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=3000,
                temperature=0.7
            )
            content = response.choices[0].message.content
            titles = []
            for line in content.split('\n'):
                if re.match(r'^\d+\.\s', line.strip()):
                    title = re.sub(r'^\d+\.\s', '', line.strip())
                    titles.append(title)
            return titles[:num]
        except Exception as e:
            logger.error(f"Error generating titles: {e}")
            return []

    def generate_short_description(self, content: str) -> str:
        text = re.sub(r'<[^>]+>', ' ', content)[:2000]
        prompt = f"Summarize this article in 100-150 words, focusing on key points for SEO. Do NOT mention any prices, amounts, per-person rates, discounts, or package names: {text}"
        try:
            os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY
            response = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.5
            )
            summary = response.choices[0].message.content.strip()
            return self._strip_price_info(summary)
        except Exception as e:
            logger.error(f"Error generating short description: {e}")
            return "Short description generation failed."

    # ----- article generation -----
    def generate_article(self, title: str, reference_text: str = "", target_keywords: List[str] = None, internal_link_hints: List[Dict] = None) -> ArticleDraft:
        if target_keywords is None:
            target_keywords = Config.PRIMARY_KEYWORDS[:5]
        if internal_link_hints is None:
            internal_link_hints = []
        prompt = self._create_content_prompt(title, reference_text, target_keywords, internal_link_hints)
        try:
            os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY
            response = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8000,
                temperature=0.7
            )
            content = response.choices[0].message.content
            logger.info(f"Raw LLM response length: {len(content)} characters")
            logger.info(f"First 200 chars: {content[:200]}")
            return self._parse_article_response(content, title, target_keywords)
        except Exception as e:
            logger.error(f"Error generating article: {e}")
            return self._create_fallback_article(title, target_keywords)

    def _create_content_prompt(self, title: str, reference_text: str, target_keywords: List[str], internal_link_hints: List[Dict]) -> str:
        keywords_str = ", ".join(target_keywords)
        location_keywords_str = ", ".join(Config.LOCATION_KEYWORDS[:3])
        internal_links_info = ""
        if internal_link_hints:
            internal_links_info = "\n\nInternal Link Suggestions:" + "".join([
                f"\n- Link to '{hint.get('title', '')}' with anchor text related to catering services" for hint in internal_link_hints[:2]
            ])
        event_packages = self._load_event_offerings()
        prompt = f"""
You are a professional SEO content writer specializing in premium catering services in Ahmedabad. Create an engaging, comprehensive blog article that ranks well on search engines and converts readers into customers.

✅ Word Count: 1000-1500 words (main content only)
✅ SEO Score Target: 80%+
✅ Keyword Density: 1-3%
✅ Location Focus: "Ahmedabad" mentioned 8-10 times naturally
✅ Do NOT mention any prices, costs, per-person rates, discounts, or specific package names.

Title: {title}
Primary Keywords: {keywords_str}
Location Keywords: {location_keywords_str}
Business Context (offerings/varieties only, no prices or package names): {event_packages}
Previous Feedback: {reference_text}
{internal_links_info}

META_TITLE: [Under 60 chars]
META_DESCRIPTION: [Under 156 chars]
URL_SLUG: [SEO-friendly, keyword-rich slug]

<h1>{title}</h1>
[Write your 1000-1500 word article with proper HTML structure]

FAQ_SECTION:
<div class="faq-section">
<h2>Frequently Asked Questions About Catering Services in Ahmedabad</h2>
[Create 5-6 detailed FAQ items]
</div>
"""
        return prompt

    # ----- parsing helpers -----
    def _extract_section(self, content: str, start_marker: str, end_marker: str) -> Optional[str]:
        try:
            start_idx = content.find(start_marker)
            if start_idx == -1:
                return None
            start_idx += len(start_marker)
            end_idx = content.find(end_marker, start_idx)
            if end_idx == -1:
                end_idx = len(content)
            return content[start_idx:end_idx].strip()
        except Exception:
            return None

    def _extract_html_content(self, content: str) -> str:
        html_content = self._extract_section(content, "URL_SLUG:", "FAQ_SECTION:")
        if not html_content:
            h1_start = content.find("<h1>")
            if h1_start != -1:
                faq_start = content.find("FAQ_SECTION:")
                html_content = content[h1_start:faq_start].strip() if faq_start != -1 else content[h1_start:].strip()
            else:
                html_match = re.search(r'<[^>]+>.*</[^>]+>', content, re.DOTALL)
                html_content = html_match.group(0) if html_match else "<h1>Article Content</h1><p>Content generation failed, please try again.</p>"
        html_content = re.sub(r'FAQ_SECTION:.*$', '', html_content, flags=re.DOTALL).strip()
        html_content = re.sub(r'JSON_LD_SCHEMA:.*$', '', html_content, flags=re.DOTALL).strip()
        return html_content

    def _extract_json_ld(self, content: str) -> Dict:
        schema_section = self._extract_section(content, "JSON_LD_SCHEMA:", "")
        if schema_section:
            try:
                return json.loads(schema_section)
            except Exception:
                pass
        return self._generate_default_schema("Catering Services")

    def _generate_default_schema(self, title: str) -> Dict:
        return {
            "@context": "https://schema.org",
            "@type": "LocalBusiness",
            "name": "Premium Catering Services Ahmedabad",
            "description": title,
            "address": {
                "@type": "PostalAddress",
                "addressLocality": "Ahmedabad",
                "addressRegion": "Gujarat",
                "addressCountry": "IN"
            },
            "telephone": "+91-7878802988",
            "url": "https://alfrescocaterings.com",
            "priceRange": "₹₹₹",
            "servesCuisine": ["Indian", "Continental", "Chinese", "Japanese", "Mexican"],
            "serviceArea": "Ahmedabad"
        }

    def _generate_default_faq(self) -> str:
        return (
            """
<div class="faq-section">
<h2>Frequently Asked Questions</h2>
<div class="faq-item">
<h3>What types of catering services do you offer in Ahmedabad?</h3>
<p>We provide comprehensive catering services including wedding catering, corporate events, birthday parties, and outdoor catering across Ahmedabad.</p>
</div>
<div class="faq-item">
<h3>Do you provide customized menus for events?</h3>
<p>Yes, we specialize in curated and customized menus featuring pan-Indian cuisines and global cuisines to suit your event requirements.</p>
</div>
</div>
"""
        )

    def _parse_article_response(self, content: str, title: str, target_keywords: List[str]) -> ArticleDraft:
        try:
            safe_title = title if title and isinstance(title, str) and title.strip() else "Default Catering Article Title"
            meta_title = (
                self._extract_section(content, "META_TITLE:", "META_DESCRIPTION:")
                or safe_title[:60]
            )
            meta_description = (
                self._extract_section(content, "META_DESCRIPTION:", "URL_SLUG:")
                or "Professional catering services in Ahmedabad"
            )
            url_slug = (
                self._extract_section(content, "URL_SLUG:", "\n")
                or safe_title.lower().replace(" ", "-").replace('"', '')[:50]
            )
            meta_title = self._strip_price_info(meta_title.strip().replace('"', ''))
            meta_description = self._strip_price_info(meta_description.strip().replace('"', ''))
            meta_title = meta_title[:60]
            meta_description = meta_description[:156]
            url_slug = url_slug.strip().replace('"', '')[:50]
            html_content = self._extract_html_content(content)
            html_content = self._strip_price_info(html_content)
            html_content = self._strip_json_ld(html_content)
            faq_section = self._extract_section(content, "FAQ_SECTION:", "JSON_LD_SCHEMA:") or self._generate_default_faq()
            faq_section = self._strip_price_info(faq_section)
            faq_section = self._strip_json_ld(faq_section)
            json_ld = self._extract_json_ld(content) or self._generate_default_schema(safe_title)
            text_content = re.sub(r'<[^>]+>', '', html_content)
            word_count = len(re.findall(r'\b\w+\b', text_content))
            safe_keywords = target_keywords if target_keywords else ["Catering Services", "Ahmedabad"]
            metadata = Metadata(
                title=meta_title,
                description=meta_description,
                url_slug=url_slug,
                canonical_url=f"https://example-catering.com/blog/{url_slug}",
                keywords=safe_keywords,
                json_ld_schema=json_ld
            )
            return ArticleDraft(
                title=safe_title,
                content_html=html_content,
                word_count=word_count,
                metadata=metadata,
                faq_section=faq_section
            )
        except Exception as e:
            logger.error(f"Error parsing article response: {e}")
            fallback_title = title if title and isinstance(title, str) else "Default Catering Article Title"
            fallback_slug = fallback_title.lower().replace(" ", "-")[:50]
            fallback_metadata = Metadata(
                title=fallback_title[:60],
                description="Professional catering services in Ahmedabad",
                url_slug=fallback_slug,
                canonical_url=f"https://example-catering.com/blog/{fallback_slug}",
                keywords=target_keywords or ["Catering Services", "Ahmedabad"],
                json_ld_schema=self._generate_default_schema(fallback_title)
            )
            return ArticleDraft(
                title=fallback_title,
                content_html="<h1>Article Generation Failed</h1><p>Please try again.</p>",
                word_count=100,
                metadata=fallback_metadata,
                faq_section=self._generate_default_faq()
            )

    def _create_fallback_article(self, title: str, keywords: List[str]) -> ArticleDraft:
        html_content = f"""
<h1>{title}</h1>
<p>Welcome to Ahmedabad's premier catering services. We specialize in wedding caterings, corporate events, and luxury caterings.</p>
<h2>Our Catering Services</h2>
<p>Our comprehensive catering services include outdoor caterings, intimate gatherings, and bespoke events across Ahmedabad.</p>
<h3>Premium Event Catering</h3>
<p>From grand weddings to corporate launch events, our culinary art and customized menus ensure memorable experiences.</p>
"""
        metadata = Metadata(
            title=title[:60],
            description=f"Professional catering services in Ahmedabad"[:156],
            url_slug=title.lower().replace(" ", "-")[:50],
            canonical_url=f"https://example-catering.com/blog/{title.lower().replace(' ', '-')[:50]}",
            keywords=keywords,
            json_ld_schema=self._generate_default_schema(title)
        )
        return ArticleDraft(
            title=title,
            content_html=html_content,
            word_count=len(re.findall(r'\b\w+\b', re.sub(r'<[^>]+>', '', html_content))),
            metadata=metadata,
            faq_section=self._generate_default_faq()
        )
