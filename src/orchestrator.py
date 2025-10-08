import os
import re
import csv
import json
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple

from .config import Config
from .models import ArticleDraft, SEOReport
from .storage.csv_manager import CSVManager
from .vectorstore.manager import VectorStoreManager
from .agents.content_generator import ContentGeneratorAgent
from .agents.seo_evaluator import SEOEvaluatorAgent
from .services.internal_linking import InternalLinkingService

logger = logging.getLogger(__name__)


class BlogGeneratorOrchestrator:
    def __init__(self):
        self.csv_manager = CSVManager()
        self.vector_store = VectorStoreManager(Config.VECTOR_STORE_PATH)
        self.content_generator = ContentGeneratorAgent()
        self.seo_evaluator = SEOEvaluatorAgent()
        self.internal_linking = InternalLinkingService(self.csv_manager, self.vector_store)

    # --- Scraped data integrations ---
    def _load_scraped_keywords(self, top_n: int = 50) -> List[str]:
        path = Config.SCRAPED_KEYWORDS_CSV
        if not os.path.exists(path):
            logger.warning(f"Scraped keywords CSV not found at {path}")
            return []
        try:
            totals: Dict[str, int] = {}
            display_kw: Dict[str, str] = {}
            has_entity: Dict[str, bool] = {}
            is_location: Dict[str, bool] = {}
            location_whitelist = set([
                s.lower() for s in [
                    "India", "Delhi", "New Delhi", "Gurgaon", "Gurugram", "Noida", "NCR",
                    "Mumbai", "Bombay", "Pune", "Bengaluru", "Bangalore", "Hyderabad",
                    "Chennai", "Kolkata", "Calcutta", "Jaipur", "Ahmednagar", "Surat",
                    "Vadodara", "Baroda", "Indore", "Bhopal", "Lucknow", "Kanpur",
                    "Chandigarh", "Mohali", "Zirakpur", "Kochi", "Cochin", "Nagpur",
                    "Patna", "Ranchi", "Visakhapatnam", "Vizag", "Coimbatore", "Thane",
                    "Ghaziabad", "Faridabad", "Meerut", "Rajkot", "Kozhikode", "Secunderabad",
                    "Ahmedabad"
                ]
            ])
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, fieldnames=None)
                for row in reader:
                    kw = (row.get('keyword') or '').strip()
                    if not kw:
                        continue
                    try:
                        freq = int(float(row.get('frequency', '1')))
                    except Exception:
                        freq = 1
                    k_norm = re.sub(r"\s+", " ", kw).strip().lower()
                    if k_norm not in display_kw:
                        display_kw[k_norm] = kw
                    totals[k_norm] = totals.get(k_norm, 0) + freq
                    cat = (row.get('category') or '').strip().lower()
                    if cat == 'entity':
                        has_entity[k_norm] = True
                    if (k_norm in location_whitelist) or any(city in k_norm for city in location_whitelist):
                        is_location[k_norm] = True
            filtered = {}
            for k_norm, total in totals.items():
                if total >= 3 or has_entity.get(k_norm, False) or is_location.get(k_norm, False):
                    if len(k_norm) >= 2:
                        filtered[k_norm] = total
            sorted_kws = sorted(filtered.items(), key=lambda x: x[1], reverse=True)
            result = [display_kw[k] for k, _ in sorted_kws[:top_n]]
            return result
        except Exception as e:
            logger.error(f"Failed to load scraped keywords: {e}")
            return []

    def _load_scraped_titles(self, max_titles: int = 20) -> List[str]:
        path = Config.SCRAPED_TITLES_CSV
        if not os.path.exists(path):
            logger.warning(f"Scraped titles CSV not found at {path}")
            return []
        try:
            titles: List[str] = []
            seen = set()
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, fieldnames=None)
                for row in reader:
                    t = (row.get('title') or '').strip().strip('"')
                    if not t:
                        vals = list(row.values())
                        if vals:
                            t = str(vals[0]).strip().strip('"')
                    if t and t.lower() not in seen:
                        seen.add(t.lower())
                        titles.append(t)
                        if len(titles) >= max_titles:
                            break
            return titles
        except Exception as e:
            logger.error(f"Failed to load scraped titles: {e}")
            return []

    def _expand_keywords_non_llm(self, seeds: List[str], location: str, num_total: int = 50) -> List[str]:
        try:
            import temp2  # type: ignore
            suggestions = temp2.aggregate_related_keywords(seeds, location, num_total)
            cleaned: List[str] = []
            seen = set()
            for kw in suggestions:
                if not isinstance(kw, str):
                    continue
                s = kw.strip()
                if not s:
                    continue
                k = s.lower()
                if k not in seen:
                    seen.add(k)
                    cleaned.append(s)
            return cleaned
        except Exception as e:
            logger.warning(f"Non-LLM keyword expansion failed: {e}")
            return []

    def _filter_keywords_to_ahmedabad(self, keywords: List[str]) -> List[str]:
        if not keywords:
            return []
        banned_locations = {
            "india","delhi","new delhi","gurgaon","gurugram","noida","ncr","mumbai","bombay",
            "pune","bengaluru","bangalore","hyderabad","chennai","kolkata","calcutta","jaipur","ahmednagar","surat","vadodara","baroda","indore","bhopal",
            "lucknow","kanpur","chandigarh","mohali","zirakpur","kochi","cochin","nagpur","patna","ranchi","visakhapatnam","vizag","coimbatore","thane","ghaziabad","faridabad","meerut","rajkot","kozhikode","secunderabad"
        }
        def is_allowed(kw: str) -> bool:
            k = kw.lower()
            if "ahmedabad" in k:
                return True
            return not any(loc in k for loc in banned_locations)
        out: List[str] = []
        seen = set()
        for kw in keywords:
            if not isinstance(kw, str) or not kw.strip():
                continue
            if is_allowed(kw):
                lk = kw.lower()
                if lk not in seen:
                    seen.add(lk)
                    out.append(kw)
        return out

    def _normalize_title_location(self, title: str) -> str:
        if not title:
            return title
        cities = [
            "Delhi", "New Delhi", "Gurgaon", "Gurugram", "Noida", "NCR", "Mumbai", "Bombay",
            "Pune", "Bengaluru", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Calcutta",
            "Jaipur", "Ahmednagar", "Surat", "Vadodara", "Baroda", "Indore", "Bhopal",
            "Lucknow", "Kanpur", "Chandigarh", "Mohali", "Zirakpur", "Kochi", "Cochin",
            "Nagpur", "Patna", "Ranchi", "Visakhapatnam", "Vizag", "Coimbatore", "Thane",
            "Ghaziabad", "Faridabad", "Meerut", "Rajkot", "Vadodara", "Kozhikode", "Secunderabad", "Ahmedabad City"
        ]
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, cities)) + r")\b", flags=re.IGNORECASE)
        return pattern.sub("Ahmedabad", title)

    def _generate_one_title(self, t: str, merged_keywords: List[str]) -> Tuple[str, int]:
        article, report = self.generate_blog(t, target_keywords=merged_keywords)
        return t, report.overall_score

    def generate_from_scraped_data(self, run_scrape: bool = False, max_articles: int = 10, top_keywords: int = 50) -> None:
        try:
            if run_scrape:
                try:
                    import web_scrapping  # type: ignore
                    logger.info("Running web scraper to refresh CSVs...")
                    web_scrapping.scrape_fossetta()
                except Exception as e:
                    logger.warning(f"Web scraping step failed or not available: {e}")
            titles = self._load_scraped_titles(max_titles=max_articles)
            if not titles:
                print("No scraped titles found to generate from.")
                return
            normalized_titles: List[str] = []
            seen_norm = set()
            for t in titles:
                nt = self._normalize_title_location(t)
                k = nt.lower()
                if k not in seen_norm:
                    seen_norm.add(k)
                    normalized_titles.append(nt)
            titles = normalized_titles
            scraped_kws = self._load_scraped_keywords(top_n=top_keywords)
            base_keywords = Config.PRIMARY_KEYWORDS + Config.LOCATION_KEYWORDS + Config.EVENT_KEYWORDS
            expanded_kws = self._expand_keywords_non_llm(
                seeds=Config.PRIMARY_KEYWORDS + Config.EVENT_KEYWORDS,
                location="Ahmedabad",
                num_total=top_keywords
            )
            merged_keywords = list(dict.fromkeys(base_keywords + scraped_kws + expanded_kws))
            merged_keywords = self._filter_keywords_to_ahmedabad(merged_keywords)
            batch_size = 50
            workers = 6
            total = len(titles)
            batch_count = (total + batch_size - 1) // batch_size
            for b in range(batch_count):
                start = b * batch_size
                end = min(start + batch_size, total)
                batch = titles[start:end]
                print(f"\n🚀 Processing batch {b+1}/{batch_count} with {len(batch)} titles...")
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_title = {executor.submit(self._generate_one_title, t, merged_keywords): t for t in batch}
                    completed = 0
                    for fut in as_completed(future_to_title):
                        t = future_to_title[fut]
                        try:
                            title_done, score = fut.result()
                            completed += 1
                            print(f"✅ [{completed}/{len(batch)} in batch {b+1}] Done: '{title_done}' with SEO {score}/100")
                        except Exception as e:
                            completed += 1
                            logger.error(f"Failed to generate for scraped title '{t}': {e}")
                            print(f"❌ [{completed}/{len(batch)} in batch {b+1}] Failed: {t} -> {e}")
        except Exception as e:
            logger.error(f"generate_from_scraped_data failed: {e}")
            print(f"❌ Failed to generate from scraped data: {e}")

    def generate_blog(self, title: str, reference_text: str = "", target_keywords: List[str] = None) -> Tuple[ArticleDraft, SEOReport]:
        if not title or not isinstance(title, str) or len(title.strip()) == 0:
            logger.error(f"Invalid title provided: {title}")
            raise ValueError("Title must be a non-empty string")
        normalized_title = self._normalize_title_location(title)
        if normalized_title != title:
            logger.info(f"Normalized title from '{title}' to '{normalized_title}'")
        title = normalized_title
        logger.info(f"Starting blog generation for: {title}")
        if target_keywords is None:
            target_keywords = Config.PRIMARY_KEYWORDS[:5] + Config.LOCATION_KEYWORDS[:2]
        best_article = None
        best_score = 0
        iteration = 1
        feedback_text = reference_text
        for iteration in range(1, Config.MAX_ITERATIONS + 1):
            logger.info(f"Generation iteration {iteration}/{Config.MAX_ITERATIONS}")
            try:
                logger.info(f"Generating content for: {title}")
                article = self.content_generator.generate_article(
                    title=title,
                    reference_text=feedback_text,
                    target_keywords=target_keywords
                )
                logger.info(f"Content generated successfully. Title: {article.title}")
                logger.info("Adding internal links...")
                article = self.internal_linking.add_internal_links(article)
                logger.info(f"Internal links added. Count: {len(article.internal_links)}")
                logger.info("Starting SEO evaluation...")
                seo_report = self.seo_evaluator.evaluate_article(article, iteration)
                logger.info("SEO evaluation completed successfully")
                logger.info(f"Iteration {iteration} SEO Score: {seo_report.overall_score}/100")
                if seo_report.overall_score > best_score:
                    best_article = article
                    best_score = seo_report.overall_score
                word_count_ok = Config.MIN_WORD_COUNT <= article.word_count <= Config.MAX_WORD_COUNT
                if seo_report.passed and word_count_ok:
                    logger.info(f"SEO threshold reached! Final score: {seo_report.overall_score}, Word count: {article.word_count}")
                    break
                elif seo_report.passed and not word_count_ok:
                    logger.info(f"SEO passed but word count {article.word_count} outside range {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT}")
                    feedback_text += f"\n\nIMPORTANT: Adjust word count to be between {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT} words. Current: {article.word_count}"
                if iteration < Config.MAX_ITERATIONS and (not seo_report.passed or not word_count_ok):
                    feedback_text += f"\n\nIteration {iteration} Score: {seo_report.overall_score}%. IMPROVE THESE AREAS:"
                    for suggestion in seo_report.improvement_suggestions:
                        feedback_text += f"\n- {suggestion}"
                    if seo_report.overall_score < Config.SEO_THRESHOLD:
                        feedback_text += f"\n\nCRITICAL: Must achieve {Config.SEO_THRESHOLD}%+ SEO score. Focus on:"
                        feedback_text += f"\n- Include more target keywords naturally in content"
                        feedback_text += f"\n- Add more 'Ahmedabad' location mentions"
                        feedback_text += f"\n- Improve heading structure with keywords"
                        feedback_text += f"\n- Add more specific details and examples"
            except Exception as e:
                logger.error(f"Error in iteration {iteration}: {e}")
                logger.error(f"Error type: {type(e).__name__}")
                logger.error(f"Error details: {str(e)}")
                logger.error(f"Full traceback: {traceback.format_exc()}")
                continue
        if best_article:
            final_report = self.seo_evaluator.evaluate_article(best_article, iteration)
            word_count_ok = Config.MIN_WORD_COUNT <= best_article.word_count <= Config.MAX_WORD_COUNT
            if final_report.overall_score >= Config.SEO_THRESHOLD and word_count_ok:
                full_content = best_article.content_html + best_article.faq_section
                short_description = self.content_generator.generate_short_description(full_content)
                article_id = self.csv_manager.save_article(best_article, short_description)
                self.vector_store.add_article(best_article, article_id)
                os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
                os.makedirs(Config.METADATA_DIR, exist_ok=True)
                metadata_filename = re.sub(r'[^a-zA-Z0-9 ]', '', best_article.title).replace(' ', '_') + '_metadata.txt'
                metadata_content = f"""<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{best_article.metadata.title}</title>
<meta name="description" content="{best_article.metadata.description}">
<meta name="keywords" content="{', '.join(best_article.metadata.keywords)}">

<!-- Canonical -->
<link rel="canonical" href="{best_article.metadata.canonical_url}">
"""
                with open(os.path.join(Config.METADATA_DIR, metadata_filename), 'w') as f:
                    f.write(metadata_content)
                os.makedirs(Config.REPORT_DIR, exist_ok=True)
                report_filename = re.sub(r'[^a-zA-Z0-9 ]', '', best_article.title).replace(' ', '_') + '_report.txt'
                with open(os.path.join(Config.REPORT_DIR, report_filename), 'w') as f:
                    f.write(self._generate_seo_report_text(final_report, best_article))
                try:
                    base_name = re.sub(r'[^a-zA-Z0-9 ]', '', best_article.title).replace(' ', '_')
                    json_filename = base_name + '.json'
                    combined_html = f"{best_article.content_html}\n{best_article.faq_section}"
                    json_payload = {
                        "title": best_article.title,
                        "generated_time": str(best_article.generated_at.strftime('%Y-%m-%d %H:%M:%S')),
                        "meta_description": best_article.metadata.description,
                        "article_content": combined_html,
                        "image_path": "",
                        "image_description": "",
                        "excerpt": short_description,
                        "category": "Catering",
                        "keywords": best_article.metadata.keywords,
                    }
                    with open(os.path.join(Config.OUTPUT_DIR, json_filename), 'w') as jf:
                        json.dump(json_payload, jf, ensure_ascii=False, indent=2)
                except Exception as e:
                    logger.warning(f"Failed to write JSON output: {e}")
                logger.info(f"✅ Blog generation completed. Final SEO score: {final_report.overall_score}")
                return best_article, final_report
            else:
                if final_report.overall_score < Config.SEO_THRESHOLD:
                    error_msg = f"Article failed to meet SEO threshold of {Config.SEO_THRESHOLD}%. Best score: {final_report.overall_score}%"
                elif not word_count_ok:
                    error_msg = f"Article failed word count requirement. Current: {best_article.word_count} words (required: {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT} words)"
                else:
                    error_msg = "Unknown failure saving article"
                logger.warning(f"❌ {error_msg}")
                raise Exception(error_msg)
        else:
            error_msg = "Failed to generate any valid article"
            logger.error(error_msg)
            raise Exception(error_msg)

    def _generate_seo_report_text(self, report: SEOReport, article: ArticleDraft) -> str:
        text = "SEO PERFORMANCE REPORT\n"
        text += f"{'='*50}\n\n"
        text += "ARTICLE INFORMATION:\n"
        text += f"Title: {article.title}\n"
        text += f"Meta Title: {article.metadata.title}\n"
        text += f"Meta Description: {article.metadata.description}\n"
        text += f"URL Slug: {article.metadata.url_slug}\n"
        text += f"URL: {article.metadata.canonical_url}\n"
        text += f"Canonical URL: {article.metadata.canonical_url}\n"
        text += f"Keywords Used: {', '.join(article.metadata.keywords)}\n"
        text += f"Keyword Count: {len(article.metadata.keywords)}\n"
        text += f"Word Count: {article.word_count}\n"
        text += f"Generated At: {article.generated_at}\n"
        text += f"Internal Links: {len(article.internal_links)}\n\n"
        text += "SEO PERFORMANCE:\n"
        text += f"Overall SEO Score: {report.overall_score}/100\n"
        text += f"Passed Threshold: {report.passed}\n"
        text += f"Iteration Number: {report.iteration_number}\n\n"
        text += "DETAILED METRICS:\n"
        for metric in report.metrics:
            text += f"- {metric.name}: {metric.score}/{metric.max_score} (Weight: {metric.weight})\n"
            text += f"  Feedback: {metric.feedback}\n\n"
        if report.improvement_suggestions:
            text += "IMPROVEMENT SUGGESTIONS:\n"
            for suggestion in report.improvement_suggestions:
                text += f"- {suggestion}\n"
        return text
