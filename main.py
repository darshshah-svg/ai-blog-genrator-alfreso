# cSPell:disable 
#!/usr/bin/env python3
"""
Production-Ready SEO-Optimized Blog Generator for Food & Catering Business
Ahmedabad-based Catering Services
This system uses a two-agent iterative workflow:
- Agent A: Content Generator (creates SEO-optimized blog content)
Tech Stack: LangChain, Pydantic, LiteLLM (now using OpenAI API), CSV (replaced SQLite)
"""
import os
import re
import json
import hashlib
import logging
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
from pydantic import BaseModel, Field, validator
from langchain.agents import initialize_agent, Tool
from langchain.memory import ConversationBufferMemory
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain_community.vectorstores import FAISS  # Updated import
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
import litellm
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    # API Configuration - Shifted to OpenAI
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    MODEL_NAME = "gpt-4o-mini"  
    
    @classmethod
    def validate_api_key(cls):
        if not cls.OPENAI_API_KEY:
            raise ValueError(
                "⚠️ OPENAI_API_KEY not found in environment variables.\n"
                "Please ensure your .env file contains:\n"
                "OPENAI_API_KEY='your-api-key-here'"
            )
        logger.info("✅ OPENAI_API_KEY loaded successfully")
   
    # Storage Configuration
    CSV_PATH = "database/articles.csv"
    TOKEN_USAGE_CSV = "database/token_usage.csv"  # New: Token tracking
    VECTOR_STORE_PATH = "vector_store"
    EVENT_PACKAGES_PATH = "/home/harsh/Downloads/Darsh/single shot blog genrator/event_packages.txt"  
    OUTPUT_DIR = "/home/harsh/Downloads/Darsh/single shot blog genrator/output"
    REPORT_DIR = "/home/harsh/Downloads/Darsh/single shot blog genrator/report"
    METADATA_DIR = "/home/harsh/Downloads/Darsh/single shot blog genrator/metadata"
    # Scraped data paths
    SCRAPED_TITLES_CSV = "/home/harsh/Downloads/Darsh/single shot blog genrator/database/blog_titles.csv"
    SCRAPED_KEYWORDS_CSV = "/home/harsh/Downloads/Darsh/single shot blog genrator/database/keywords.csv"
   
    # SEO Configuration
    MIN_WORD_COUNT = 1000
    MAX_WORD_COUNT = 1500
    SEO_THRESHOLD = 80
    MAX_ITERATIONS = 3
   
    # Business Keywords
    PRIMARY_KEYWORDS = [
        "Catering Services", "Outdoor Caterings", "Wedding Caterings",
        "Pre-Wedding Events", "Post-Wedding Event", "Birthday Parties",
        "Intimate Gatherings", "Corporate Events", "Launch Events",
        "Bespoke Events", "Event Planners", "Wedding Planners",
        "Pan-Indian Cuisines", "Global Cuisines", "Curated Menus",
        "Customized Menus", "Grand Weddings", "Premium Catering Services",
        "Culinary Art", "Event Catering", "Luxury Caterings",
        "Luxury Events", "Gourmet Food"
    ]
   
    LOCATION_KEYWORDS = [
        "Ahmedabad", "best caterers in Ahmedabad",
        "wedding catering services in Ahmedabad",
        "corporate catering Ahmedabad", "outdoor party catering Ahmedabad",
        "best caterers in Ahmedabad for wedding",
        "best caterers in Ahmedabad for birthday party",
        "best caterers in Ahmedabad for corporate events"
    ]
   
    EVENT_KEYWORDS = [
        "Wedding Caterings", "Pre-Wedding Events", "Post-Wedding Parties",
        "Birthday Parties", "Intimate Gatherings", "Corporate Events", "Launch Events"
    ]

# Pydantic Models (removed image_alt_texts)
class Metadata(BaseModel):
    title: str = Field(..., max_length=60, description="Meta title under 60 characters")
    description: str = Field(..., max_length=156, description="Meta description under 156 characters")
    url_slug: str = Field(..., description="SEO-friendly URL slug")
    canonical_url: str = Field(..., description="Canonical URL")
    keywords: List[str] = Field(..., description="Target keywords")
    json_ld_schema: Dict = Field(..., description="JSON-LD structured data")

class InternalLink(BaseModel):
    anchor_text: str
    target_url: str
    relevance_score: float

class ArticleDraft(BaseModel):
    title: str
    content_html: str
    word_count: int
    metadata: Metadata
    internal_links: List[InternalLink] = Field(default_factory=list)
    faq_section: str
    generated_at: datetime = Field(default_factory=datetime.now)
   
    @validator('word_count')
    def validate_word_count(cls, v):
        if not (Config.MIN_WORD_COUNT <= v <= Config.MAX_WORD_COUNT):
            logger.warning(f"Word count {v} outside optimal range")
        return v

class SEOMetric(BaseModel):
    name: str
    score: int
    weight: int
    max_score: int
    feedback: str

class SEOReport(BaseModel):
    overall_score: int
    metrics: List[SEOMetric]
    passed: bool = Field(default=False)
    improvement_suggestions: List[str]
    iteration_number: int
    evaluated_at: datetime = Field(default_factory=datetime.now)
   
    @validator('overall_score')
    def validate_score(cls, v):
        return max(0, min(100, v))

# CSV Manager (updated to include article_id)
class CSVManager:
    def __init__(self, csv_path: str = Config.CSV_PATH):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)  # Ensure directory exists
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['article_id', 'title', 'url', 'short_description', 'keywords'])  # Added article_id
   
    def save_article(self, article: ArticleDraft, short_description: str) -> str:
        """Save article details to CSV and return article_id"""
        article_id = hashlib.md5(article.title.encode()).hexdigest()[:8]  # Generate 8-char hash of title
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                article_id,  # Save article_id
                article.title,
                article.metadata.canonical_url,
                short_description,
                ','.join(article.metadata.keywords)
            ])
       
        logger.info(f"Article saved to CSV: {article.title} (ID: {article_id})")
        return article_id  # Return hash as ID
   
    def get_all_articles(self):
        """Retrieve all articles from CSV"""
        articles = []
        if os.path.exists(self.csv_path):
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Handle different CSV column formats
                    title = row.get('title', '') or row.get('Title', '') or row.get('1', '')  # Column 1 is title
                    url = row.get('url', '') or row.get('URL', '') or row.get('2', '')  # Column 2 is URL
                    description = row.get('short_description', '') or row.get('description', '') or row.get('3', '')  # Column 3 is description
                    keywords = row.get('keywords', '') or row.get('Keywords', '') or row.get('4', '')  # Column 4 is keywords
                    
                    if title:  # Only add if we have a title
                        articles.append({
                            'article_id': row.get('article_id', '') or row.get('0', ''),  # Column 0 is article_id
                            'title': title.strip('"'),  # Remove quotes
                            'url': url.strip('"'),
                            'short_description': description.strip('"'),
                            'keywords': keywords.strip('"').split(',') if keywords else []
                        })
        return articles

# Token Usage Tracker
class TokenUsageTracker:
    """Track API token usage for cost optimization and monitoring"""
    def __init__(self, csv_path: str = Config.TOKEN_USAGE_CSV):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        
        # Initialize CSV with headers if it doesn't exist
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 
                    'usage_type', 
                    'prompt_tokens', 
                    'completion_tokens', 
                    'total_tokens',
                    'model',
                    'estimated_cost_usd',
                    'cumulative_tokens'
                ])
    
    def log_usage(self, usage_type: str, response, model: str = "gpt-4o-mini"):
        """
        Log token usage from API response
        
        Args:
            usage_type: Description of what the API call was used for
            response: LiteLLM response object containing usage data
            model: Model name for cost estimation
        """
        try:
            # Extract token usage from response
            if response is None:
                logger.warning(f"Response is None for {usage_type}, cannot log usage")
                return
            
            usage = response.usage if hasattr(response, 'usage') else None
            if not usage:
                logger.warning(f"No usage data in response for {usage_type}")
                return
            
            prompt_tokens = usage.prompt_tokens if hasattr(usage, 'prompt_tokens') else 0
            completion_tokens = usage.completion_tokens if hasattr(usage, 'completion_tokens') else 0
            total_tokens = usage.total_tokens if hasattr(usage, 'total_tokens') else (prompt_tokens + completion_tokens)
            
            # Estimate cost (GPT-4o-mini pricing as of 2024)
            # Input: $0.150 per 1M tokens, Output: $0.600 per 1M tokens
            input_cost = (prompt_tokens / 1_000_000) * 0.150
            output_cost = (completion_tokens / 1_000_000) * 0.600
            estimated_cost = input_cost + output_cost
            
            # Calculate cumulative tokens
            cumulative = self._get_cumulative_tokens() + total_tokens
            
            # Log to CSV
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp,
                    usage_type,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    model,
                    f"{estimated_cost:.6f}",
                    cumulative
                ])
            
            logger.info(f"📊 Token Usage - {usage_type}: {total_tokens} tokens (Prompt: {prompt_tokens}, Completion: {completion_tokens}, Cost: ${estimated_cost:.6f})")
            
        except Exception as e:
            logger.error(f"Error logging token usage: {e}")
    
    def _get_cumulative_tokens(self) -> int:
        """Get cumulative token count from CSV"""
        try:
            if not os.path.exists(self.csv_path):
                return 0
            
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if rows:
                    last_row = rows[-1]
                    return int(last_row.get('cumulative_tokens', 0))
            return 0
        except Exception as e:
            logger.error(f"Error reading cumulative tokens: {e}")
            return 0
    
    def get_usage_summary(self) -> Dict:
        """Get summary statistics of token usage"""
        try:
            if not os.path.exists(self.csv_path):
                return {
                    'total_tokens': 0,
                    'total_cost': 0.0,
                    'total_calls': 0,
                    'by_usage_type': {}
                }
            
            total_tokens = 0
            total_cost = 0.0
            total_calls = 0
            by_usage_type = {}
            
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    total_calls += 1
                    tokens = int(row.get('total_tokens', 0))
                    cost = float(row.get('estimated_cost_usd', 0))
                    usage_type = row.get('usage_type', 'unknown')
                    
                    total_tokens += tokens
                    total_cost += cost
                    
                    if usage_type not in by_usage_type:
                        by_usage_type[usage_type] = {'tokens': 0, 'cost': 0.0, 'calls': 0}
                    by_usage_type[usage_type]['tokens'] += tokens
                    by_usage_type[usage_type]['cost'] += cost
                    by_usage_type[usage_type]['calls'] += 1
            
            return {
                'total_tokens': total_tokens,
                'total_cost': total_cost,
                'total_calls': total_calls,
                'by_usage_type': by_usage_type
            }
        except Exception as e:
            logger.error(f"Error getting usage summary: {e}")
            return {'total_tokens': 0, 'total_cost': 0.0, 'total_calls': 0, 'by_usage_type': {}}

# Vector Store Manager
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
        """Add article to vector store for semantic search"""
        try:
            # Create text chunks
            text_content = self.extract_text_from_html(article.content_html)
            chunks = self.text_splitter.split_text(text_content)
           
            # Store with metadata
            metadatas = []
            for idx in range(len(chunks)):
                metadatas.append({
                    'article_id': article_id,  # Use hashed article_id
                    'title': article.title,
                    'chunk_index': idx
                })
           
            # Initialize or update vector store
            if self.vector_store is None:
                self.vector_store = FAISS.from_texts(chunks, self.embeddings, metadatas=metadatas)
            else:
                self.vector_store.add_texts(chunks, metadatas=metadatas)
               
            # Save to disk
            if not os.path.exists(self.store_path):
                os.makedirs(self.store_path)
            self.vector_store.save_local(self.store_path)
            logger.info(f"Vector store updated: added {len(chunks)} chunks for article_id={article_id}")
           
        except Exception as e:
            logger.error(f"Error adding article to vector store: {e}")
           
    def extract_text_from_html(self, html_content: str) -> str:
        """Extract plain text from HTML content"""
        text = re.sub(r'<[^>]+>', ' ', html_content)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
       
    def find_similar_articles(self, query_text: str, k: int = 3) -> List[Dict]:
        """Find similar articles for internal linking"""
        if self.vector_store is None:
            try:
                # Ensure compatibility with newer LangChain versions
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
                # score is distance; convert to stable 0..1 similarity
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

# Content Generator Agent
class ContentGeneratorAgent:
    def __init__(self, model_name: str = Config.MODEL_NAME):
        self.model_name = model_name
        self.token_tracker = TokenUsageTracker()  # Initialize token tracker
        litellm.set_verbose = False
    
    def _sanitize_offering_line(self, line: str) -> Optional[str]:
        """Sanitize a single line from the event packages file to keep only service/variety info.
        - Removes currency symbols, numbers, and package-tier words.
        - Returns None if the line doesn't look like an offering.
        """
        if not line:
            return None
        # Drop obvious non-content lines
        raw = line.strip()
        if not raw:
            return None
        # Remove bullets and separators
        raw = re.sub(r"^[\-\d\.)\s]+", "", raw)
        # Remove currency mentions and numbers (e.g., Rs. 1,999, INR 5000, $299, 20,000/-)
        raw = re.sub(r"(rs\.?|inr|usd|\$|₹)\s*[\d,]+(?:\s*/-)?", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"[\d,]+(?:\s*/-)?", "", raw)
        # Remove words indicating package tiers or explicit package names
        raw = re.sub(r"\b(package|pkg|silver|gold|platinum|diamond|basic|standard|premium|deluxe)\b", "", raw, flags=re.IGNORECASE)
        # Remove price-related words
        raw = re.sub(r"\b(price|pricing|cost|rate|charges|fees|per person|pp)\b", "", raw, flags=re.IGNORECASE)
        # Collapse extra spaces
        raw = re.sub(r"\s+", " ", raw).strip(" -:•.\t\n\r")
        # Heuristic: keep lines that look like service/cuisine/variety phrases
        if len(raw) < 3:
            return None
        return raw

    def _load_event_offerings(self) -> str:
        """Load the event packages file and return a comma-separated summary of offerings/varieties only,
        with all prices and package names removed.
        """
        try:
            with open(Config.EVENT_PACKAGES_PATH, 'r') as f:
                lines = f.read().splitlines()
        except Exception as e:
            logger.warning(f"Event packages file not found or unreadable: {e}")
            return "No event packages details available."

        offerings = []
        seen = set()
        for ln in lines:
            item = self._sanitize_offering_line(ln)
            if item and item.lower() not in seen:
                seen.add(item.lower())
                offerings.append(item)

        # Limit size to keep prompts efficient
        if not offerings:
            return "No event packages details available."
        return ", ".join(offerings[:100])

    def _strip_price_info(self, text: str) -> str:
        """Remove any direct price mentions and package names from text.
        - Strips currency symbols with numbers (₹, RS, INR, $, USD) and formatted numbers like 1,999/-
        - Removes common price phrases (per person, pp, price, pricing, cost, rate, charges, fees)
        - Removes explicit 'package' mentions
        """
        if not text:
            return text
        cleaned = text
        # Remove currency expressions and numbers
        cleaned = re.sub(r"(rs\.?|inr|usd|usd\.|\$|₹)\s*[\d,]+(?:\s*/-)?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"[\d]{1,3}(?:,[\d]{2,3})+(?:\s*/-)?", "", cleaned)  # 1,999 or 20,000/-
        cleaned = re.sub(r"\b[\d]+\s*(?:per\s*person|pp)\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(price|pricing|cost|rate|charges|fees)\b[:\s]*", "", cleaned, flags=re.IGNORECASE)
        # Note: Do NOT remove standalone numbers (e.g., years like 2025) unless coupled with currency/per-person context
        # Remove 'package' keyword occurrences
        cleaned = re.sub(r"\bpackage(s)?\b", "", cleaned, flags=re.IGNORECASE)
        # Normalize whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned
    
    def _strip_json_ld(self, text: str) -> str:
        """Remove any JSON-LD schema blocks that the model might have embedded in the content.
        Handles:
        - <script type="application/ld+json"> ... </script>
        - <JSON_LD_SCHEMA> ... </JSON_LD_SCHEMA>
        - Fenced blocks that look like triple-backtick JSON-LD dumps
        """
        if not text:
            return text
        cleaned = text
        # Remove <script type="application/ld+json"> blocks
        cleaned = re.sub(r"<script[^>]*type=\"application/ld\+json\"[^>]*>.*?</script>", "", cleaned, flags=re.DOTALL|re.IGNORECASE)
        # Remove custom <JSON_LD_SCHEMA> ... </JSON_LD_SCHEMA> sections
        cleaned = re.sub(r"<JSON_LD_SCHEMA>.*?</JSON_LD_SCHEMA>", "", cleaned, flags=re.DOTALL|re.IGNORECASE)
        # Remove fenced code blocks that likely contain JSON-LD
        cleaned = re.sub(r"```[a-zA-Z]*\s*\{[\s\S]*?\}\s*```", "", cleaned)
        # Normalize whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned
    def generate_titles_with_reference(self, num: int = 10, reference_titles: List[str] = None) -> List[str]:
        """Generate NEW unique titles using scraped titles as reference/inspiration"""
        if reference_titles is None:
            reference_titles = []
        
        keywords_str = ", ".join(Config.PRIMARY_KEYWORDS + Config.LOCATION_KEYWORDS + Config.EVENT_KEYWORDS)
        event_packages = self._load_event_offerings()
        
        # Format reference titles as examples
        reference_examples_text = ""
        if reference_titles:
            reference_examples_text = "\n\nReference Titles from Competitors (use these as INSPIRATION, create SIMILAR but UNIQUE titles):\n"
            for i, title in enumerate(reference_titles[:15], 1):
                reference_examples_text += f"{i}. {title}\n"
        
        prompt = f"""
Generate {num} BRAND NEW, UNIQUE blog title ideas for a premium catering business in Ahmedabad.

CRITICAL INSTRUCTIONS:
1. Use the reference titles below as INSPIRATION ONLY - DO NOT copy them directly
2. Create SIMILAR style titles but with DIFFERENT wording, angles, and focus
3. Make each title UNIQUE and creative
4. Focus on Ahmedabad specifically
5. Use these keywords naturally: {keywords_str}
6. Incorporate these offerings: {event_packages}
7. NO prices, amounts, or package names
8. Length: 50-70 characters
9. Mix categories: Wedding, Corporate, Birthday, Luxury, Cuisine, Event Planning
{reference_examples_text}

EXAMPLES OF WHAT TO DO:
Reference: "Best Caterers in Delhi for Weddings"
✅ GOOD: "Top Wedding Catering Experts in Ahmedabad 2025"
✅ GOOD: "Ahmedabad's Premier Wedding Food Services"
❌ BAD: "Best Caterers in Ahmedabad for Weddings" (too similar!)

Reference: "Luxury Event Catering Services"
✅ GOOD: "Exclusive Gourmet Catering for Upscale Events in Ahmedabad"
✅ GOOD: "Premium Event Dining Experiences in Ahmedabad"
❌ BAD: "Luxury Event Catering Services in Ahmedabad" (too similar!)

Now generate {num} UNIQUE titles:
1.
2.
3.
...
"""
        
        try:
            os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY
            response = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
                temperature=0.8  # Higher temperature for more creativity
            )
            
            if response:
                self.token_tracker.log_usage("generate_titles_with_reference", response, self.model_name)
            
            content = response.choices[0].message.content
            titles = []
            for line in content.split('\n'):
                if re.match(r'^\d+\.\s', line.strip()):
                    title = re.sub(r'^\d+\.\s', '', line.strip())
                    if title:  # Only add non-empty titles
                        titles.append(title)
            
            logger.info(f"Generated {len(titles)} new unique titles using reference")
            return titles[:num]
        except Exception as e:
            logger.error(f"Error generating titles with reference: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            # Fallback to regular title generation
            return self.generate_titles(num)
    
    def generate_titles(self, num: int = 100) -> List[str]:
        """Generate unique SEO-optimized titles using LLM, based on reference examples"""
        keywords_str = ", ".join(Config.PRIMARY_KEYWORDS + Config.LOCATION_KEYWORDS + Config.EVENT_KEYWORDS)
        
        # Load sanitized offerings (no prices or package names)
        event_packages = self._load_event_offerings()
       
        # Reference examples from user
        reference_examples = """
Reference Title Examples (use this style: keyword-rich, natural, long-tail, intent-based, click-worthy hooks, evergreen + trends, mix of categories like Wedding, Corporate, Birthday, Luxury, Cuisine, Event Planning):

Wedding & Pre-Wedding Focus:
- "Top Wedding Catering Trends Every Couple Must Know" Keywords: Wedding Caterings, Grand Weddings, Luxury Caterings, Wedding Planners (SEO: Long-tail trends for high clicks)
- "How to Choose the Right Caterer for Your Dream Wedding" Keywords: Wedding Caterings, Premium Catering Services, Event Catering, Wedding Planners (SEO: How-to for intent traffic)
- "Global Cuisines That Elevate Your Wedding Feast" Keywords: Global Cuisines, Gourmet Food, Luxury Caterings (SEO: Long-tail for unique menus)

Corporate & Private Events:
- "How Corporate Event Catering Can Impress Clients & Teams" Keywords: Corporate Events, Bespoke Events, Premium Catering Services (SEO: Value-driven hook for CTR)
- "Cocktail Party Catering Ideas to Wow Your Guests" Keywords: Intimate Gatherings, Cocktail Party Catering, Gourmet Food (SEO: Niche event searches)
- "Healthy Catering Options for Corporate Wellness Programs" Keywords: Healthy Catering, Corporate Events, Customized Menus (SEO: Trend keyword 'wellness')

Birthday & Intimate Gatherings:
- "Creative Catering Ideas for an Intimate Gathering" Keywords: Intimate Gatherings, Customized Menus, Event Catering (SEO: Inspiration for top-of-funnel)
- "Birthday Party Catering: From Kids’ Celebrations to Milestone Events" Keywords: Birthday Parties, Event Catering, Curated Menus (SEO: Covers multiple audiences)

Luxury & Premium Experiences:
- "What Defines Luxury Catering in 2025?" Keywords: Luxury Caterings, Premium Catering Services, Luxury Events (SEO: Year-based for freshness)
- "Why Luxury Events Deserve Bespoke Catering Services" Keywords: Bespoke Events, Luxury Events, Culinary Art (SEO: Premium client targeting)
- "Experiential Catering: Beyond Food, Creating Memories" Keywords: Experiential Catering, Luxury Events, Gourmet Food (SEO: Trending concept)

Cuisine & Food Trends:
- "Exploring the Best Pan-Indian Regional Flavors for Your Event" Keywords: Pan-Indian Cuisines, Event Catering, Signature Dishes (SEO: Regional food queries)
- "Fusion Cuisines: Blending Cultures on a Plate for Weddings" Keywords: Fusion Cuisine Caterers, Wedding Caterings, Customized Menus (SEO: Modern options)
- "Vegan & Vegetarian Catering: Trend or Timeless?" Keywords: Vegan Catering, Vegetarian Menus, Healthy Catering Options (SEO: Dietary niche boom)

Event Planning Synergies:
- "Why Hiring Event Planners and Caterers Together Is a Game-Changer" Keywords: Event Planners, Event Catering, Luxury Events (SEO: Dual-intent)
- "Checklist for Planning a Bespoke Luxury Event with Catering" Keywords: Bespoke Events, Luxury Caterings, Curated Menus (SEO: Listicle for ranking)

Why These Are Best: Keyword-rich but natural, cover search intent (info/transactional), long-tail phrases, click-worthy hooks, evergreen + trends, low competition.
"""

        prompt = f"""
Generate {num} unique, SEO-optimized blog title ideas for a premium catering business in Ahmedabad.
Use these keywords as inspiration: {keywords_str}
Incorporate details ONLY from these offerings/varieties (no prices or package names): {event_packages}
CRITICAL: Do NOT mention any prices, amounts, discounts, per-person rates, or package names in the titles.
Follow the reference examples style: {reference_examples}
Titles should be 50-60 characters, target local searches (e.g., 'Best Wedding Catering in Ahmedabad'), be varied across categories (Wedding, Corporate, Birthday, Luxury, Cuisine, Event Planning), and help with SEO for events like weddings, birthdays, corporate.
Output as numbered list:
1. Title 1
2. Title 2
...
"""

        try:
            # Set environment variable for OpenAI
            os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY
            
            response = litellm.completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=3000,
                temperature=0.7
            )
            
            # Log token usage
            self.token_tracker.log_usage("generate_titles", response, self.model_name)
           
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
        """Generate a short SEO-friendly description, then sanitize to remove any pricing/package info."""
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
            
            # Log token usage
            if response:
                self.token_tracker.log_usage("generate_short_description", response, self.model_name)
            else:
                logger.warning("generate_short_description: No response received, cannot log tokens")
            
            summary = response.choices[0].message.content.strip()
            return self._strip_price_info(summary)
        except Exception as e:
            logger.error(f"Error generating short description: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            return "Short description generation failed."

    def generate_article(self, title: str, reference_text: str = "",
                         target_keywords: List[str] = None,
                         internal_link_hints: List[Dict] = None) -> ArticleDraft:
        """Generate SEO-optimized blog article from a title using LLM, with price/package sanitization."""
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
            
            # Log token usage
            if response:
                self.token_tracker.log_usage("generate_article", response, self.model_name)
            else:
                logger.warning("generate_article: No response received, cannot log tokens")
            
            content = response.choices[0].message.content
            logger.info(f"Raw LLM response length: {len(content)} characters")
            logger.info(f"First 200 chars: {content[:200]}")
            # Parse to ArticleDraft; parsing routine already sanitizes meta/content/FAQ
            return self._parse_article_response(content, title, target_keywords)
        except Exception as e:
            logger.error(f"Error generating article: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            if "rate limit" in str(e).lower():
                logger.error("⚠️ Rate limit hit - API call failed, no tokens logged")
            return self._create_fallback_article(title, target_keywords)
    def _create_content_prompt(self, title: str, reference_text: str,
                              target_keywords: List[str], internal_link_hints: List[Dict]) -> str:
        """Create comprehensive prompt for content generation"""
        
        keywords_str = ", ".join(target_keywords)
        location_keywords_str = ", ".join(Config.LOCATION_KEYWORDS[:3])
        
        internal_links_info = ""
        if internal_link_hints:
            internal_links_info = "\n\nInternal Link Suggestions:"
            for hint in internal_link_hints[:2]:
                internal_links_info += f"\n- Link to '{hint.get('title', '')}' with anchor text related to catering services"
        
        # Load sanitized offerings summary (no prices or package names)
        event_packages = self._load_event_offerings()
       
        prompt = f"""
You are a professional SEO content writer specializing in premium catering services in Ahmedabad. Create an engaging, comprehensive blog article that ranks well on search engines and converts readers into customers.

🎯 CONTENT REQUIREMENTS:
{{ ... }}
✅ Word Count: 1000-1500 words (main content only)
✅ SEO Score Target: 80%+ optimization
✅ Keyword Density: 1-3% for primary keywords
✅ Location Focus: "Ahmedabad" mentioned 8-10 times naturally
✅ Engagement: Include specific examples, benefits, and actionable insights
 ✅ CRITICAL: Do NOT mention any prices, costs, per-person rates, discounts, or specific package names. Refer only to offerings and service categories. If pricing context is needed, use phrases like "tailored quotes" or "pricing on request" without numbers.

📝 ARTICLE SPECIFICATIONS:
Title: {title}
Primary Keywords: {keywords_str}
Location Keywords: {location_keywords_str}
Business Context (offerings/varieties only, no prices or package names): {event_packages}
Previous Feedback: {reference_text}
{internal_links_info}

🏗️ CONTENT STRUCTURE:

1. COMPELLING INTRODUCTION (200-250 words):
   • Start with an attention-grabbing hook about Ahmedabad's catering scene
   • Include primary keyword in the first 50 words
   • Mention "Ahmedabad" 2-3 times naturally
   • Create curiosity about what readers will discover
   • Address the reader's pain point or desire

2. MAIN SECTION 1 (300-350 words) - H2: [Service Excellence Focus]:
   • Deep dive into specific catering services offered
   • Include real examples and tangible benefits
   • Use 2-3 primary keywords organically
   • Add practical details (menu options, service styles)
   • Include customer success stories or testimonials

3. MAIN SECTION 2 (300-350 words) - H2: [Ahmedabad Market Expertise]:
   • Highlight local market knowledge and cultural understanding
   • Mention popular Ahmedabad venues and event preferences
   • Reference local festivals, traditions, and food preferences
   • Use "Ahmedabad" 3-4 times with location keywords
   • Show competitive advantages in the local market

4. MAIN SECTION 3 (200-250 words) - H2: [Process & Value"""  """ Proposition]:
   • Explain the booking/planning process step-by-step
   • Communicate value and customization clearly without listing prices or package names
   • Highlight unique selling points and differentiators
   • Add trust signals (certifications, experience, awards)
   • Use remaining keywords naturally

5. STRONG CONCLUSION (100-150 words):
   • Summarize the top 3 key benefits
   • Include a compelling call-to-action
   • Provide clear contact information
   • Create urgency or limited-time appeal
   • Final strategic keyword placement

🔍 SEO OPTIMIZATION GUIDELINES:
• Use H1 for title, H2 for main sections, H3 for subsections
• Include target keywords in headings naturally
• Write scannable paragraphs (3-5 sentences each)
• Add bullet points and numbered lists for readability
• Include specific details: locations, menu items (do not include prices)
• Reference local landmarks, areas, and cultural elements
• Use semantic keywords and related terms

✍️ WRITING STYLE:
• Professional yet approachable tone
• Authoritative but not intimidating
• Locally relevant with cultural sensitivity
• Action-oriented language
• Customer-focused benefits

📋 EXACT OUTPUT FORMAT:
META_TITLE: [Under 60 characters, include primary keyword]
META_DESCRIPTION: [Under 156 characters, compelling with keywords and location]
URL_SLUG: [SEO-friendly, keyword-rich slug]

<h1>{title}</h1>

[Write your 1000-1500 word article with proper HTML structure, following the content structure above]

FAQ_SECTION:
<div class="faq-section">
<h2>Frequently Asked Questions About Catering Services in Ahmedabad</h2>
[Create 5-6 detailed FAQ items with H3 questions and comprehensive answers that address common customer concerns]
</div>

⚠️ CRITICAL: Follow the exact output format. Count words carefully - main content must be 1000-1500 words. Write detailed, valuable content that serves the reader while optimizing for search engines. Do NOT include any price amounts, symbols, or package names anywhere in the output. Do NOT include any JSON-LD or schema blocks in the content.
"""
        return prompt
       
    def _parse_article_response(self, content: str, title: str, target_keywords: List[str]) -> ArticleDraft:
        """Parse the LLM response into ArticleDraft structure"""
        try:
            # Ensure we have a valid title from the start
            safe_title = title if title and isinstance(title, str) and title.strip() else "Default Catering Article Title"
            logger.info(f"Processing article with title: {safe_title}")

            # Extract components using regex (handle multiple formats)
            meta_title = (
                self._extract_section(content, "META_TITLE:", "META_DESCRIPTION:") or 
                self._extract_section(content, "<META_TITLE>", "</META_TITLE>") or 
                self._extract_section(content, "<meta_title>", "</meta_title>") or
                self._extract_section(content, "<META_TITLE>", "<META_DESCRIPTION>") or
                self._extract_section(content, "<meta_title>", "<meta_description>") or
                safe_title[:60]
            )
            
            meta_description = (
                self._extract_section(content, "META_DESCRIPTION:", "URL_SLUG:") or 
                self._extract_section(content, "<META_DESCRIPTION>", "</META_DESCRIPTION>") or
                self._extract_section(content, "<meta_description>", "</meta_description>") or
                self._extract_section(content, "<META_DESCRIPTION>", "<URL_SLUG>") or
                self._extract_section(content, "<meta_description>", "<url_slug>") or
                "Professional catering services in Ahmedabad"
            )
            
            url_slug = (
                self._extract_section(content, "URL_SLUG:", "\n") or 
                self._extract_section(content, "<URL_SLUG>", "</URL_SLUG>") or
                self._extract_section(content, "<url_slug>", "</url_slug>") or
                self._extract_section(content, "<URL_SLUG>", "<") or
                safe_title.lower().replace(" ", "-").replace('"', '')[:50]
            )

            # Clean and validate extracted values - Remove ** markers and quotes
            meta_title = meta_title.strip().replace('"', '').replace('**', '').strip() if meta_title else safe_title[:60]
            meta_description = meta_description.strip().replace('"', '').replace('**', '').strip() if meta_description else "Professional catering services in Ahmedabad"
            url_slug = url_slug.strip().replace('"', '').replace('**', '').strip() if url_slug else safe_title.lower().replace(" ", "-")[:50]

            # Strip any price/package info and ** markers from meta fields, then ensure proper lengths
            meta_title = self._strip_price_info(meta_title).replace('**', '').strip()
            meta_description = self._strip_price_info(meta_description).replace('**', '').strip()
            url_slug = url_slug.replace('**', '').strip()
            meta_title = meta_title[:60] if len(meta_title) > 60 else meta_title
            meta_description = meta_description[:156] if len(meta_description) > 156 else meta_description
            url_slug = url_slug[:50] if len(url_slug) > 50 else url_slug

            # Extract main HTML content and sanitize to remove any prices/packages, ** markers, and embedded JSON-LD
            html_content = self._extract_html_content(content)
            html_content = self._strip_price_info(html_content)
            html_content = self._strip_json_ld(html_content)
            html_content = html_content.replace('**', '').strip()
            faq_section = self._extract_section(content, "FAQ_SECTION:", "JSON_LD_SCHEMA:") or self._generate_default_faq()
            faq_section = self._strip_price_info(faq_section)
            faq_section = self._strip_json_ld(faq_section)
            faq_section = faq_section.replace('**', '').strip()
           
            # Extract JSON-LD schema
            json_ld = self._extract_json_ld(content) or self._generate_default_schema(safe_title)
           
            # Count words
            text_content = re.sub(r'<[^>]+>', '', html_content)
            word_count = len(re.findall(r'\b\w+\b', text_content))
            logger.info(f"Extracted HTML content length: {len(html_content)} chars")
            logger.info(f"Text content length: {len(text_content)} chars")
            logger.info(f"Calculated word count: {word_count}")
           
            # Create metadata with validated values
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
            logger.error(f"Content preview: {content[:500] if content else 'No content'}")
            
            # Return a completely safe fallback article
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
       
    def _extract_section(self, content: str, start_marker: str, end_marker: str) -> Optional[str]:
        """Extract section between markers"""
        try:
            start_idx = content.find(start_marker)
            if start_idx == -1:
                return None
            start_idx += len(start_marker)
           
            end_idx = content.find(end_marker, start_idx)
            if end_idx == -1:
                end_idx = len(content)
               
            return content[start_idx:end_idx].strip()
        except:
            return None
           
    def _extract_html_content(self, content: str) -> str:
        """Extract main HTML content from response"""
        # Look for content between URL_SLUG and FAQ_SECTION
        html_content = self._extract_section(content, "URL_SLUG:", "FAQ_SECTION:")
       
        if not html_content:
            # Try alternative extraction - look for <h1> tag start
            h1_start = content.find("<h1>")
            if h1_start != -1:
                faq_start = content.find("FAQ_SECTION:")
                if faq_start != -1:
                    html_content = content[h1_start:faq_start].strip()
                else:
                    # Take everything from h1 to end if no FAQ section found
                    html_content = content[h1_start:].strip()
            else:
                # Fallback: look for any HTML-like content
                html_match = re.search(r'<[^>]+>.*</[^>]+>', content, re.DOTALL)
                if html_match:
                    html_content = html_match.group(0)
                else:
                    html_content = "<h1>Article Content</h1><p>Content generation failed, please try again.</p>"
        
        # Clean up any trailing markers
        html_content = re.sub(r'FAQ_SECTION:.*$', '', html_content, flags=re.DOTALL).strip()
        html_content = re.sub(r'JSON_LD_SCHEMA:.*$', '', html_content, flags=re.DOTALL).strip()
               
        return html_content
       
    def _extract_json_ld(self, content: str) -> Dict:
        """Extract JSON-LD schema"""
        schema_section = self._extract_section(content, "JSON_LD_SCHEMA:", "")
       
        if schema_section:
            try:
                return json.loads(schema_section)
            except:
                pass
               
        return self._generate_default_schema("Catering Services")
       
    def _generate_default_schema(self, title: str) -> Dict:
        """Generate default JSON-LD schema - Update with your business details"""
        return {
            "@context": "https://schema.org",
            "@type": "LocalBusiness",
            "name": "Premium Catering Services Ahmedabad",  # Change to your business name
            "description": title,
            "address": {
                "@type": "PostalAddress",
                "addressLocality": "Ahmedabad",
                "addressRegion": "Gujarat",
                "addressCountry": "IN"
            },
            "telephone": "+91-7878802988",  # Change to your real phone number
            "url": "https://alfrescocaterings.com",  # Change to your website URL
            "priceRange": "₹₹₹",
            "servesCuisine": ["Indian", "Continental", "Chinese", "Japanese", "Mexican"],  # Update with your cuisines
            "serviceArea": "Ahmedabad"
            # Add if needed: "email": "info@yourbusiness.com"
        }
       
    def _generate_default_faq(self) -> str:
        """Generate default FAQ section"""
        return """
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
       
    def _create_fallback_article(self, title: str, keywords: List[str]) -> ArticleDraft:
        """Create a basic article structure when generation fails"""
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

# SEO Evaluator Agent (removed image alt coverage, redistributed 5 points to keyword integration)
class SEOEvaluatorAgent:
    def __init__(self):
        self.scoring_weights = {
            'title_meta_optimization': 15,
            'keyword_integration': 25,  # Increased by 5 from original 20
            'service_location_keywords': 20,
            'heading_structure': 10,
            'word_count': 10,
            'readability_engagement': 10,
            'faq_section': 5,
            'internal_linking': 5
        }
       
    def evaluate_article(self, article: ArticleDraft, iteration_number: int = 1) -> SEOReport:
        """Comprehensive SEO evaluation of the article"""
       
        metrics = []
       
        # 1. Title/Meta Optimization (15 points)
        title_score = self._evaluate_title_meta(article)
        metrics.append(SEOMetric(
            name="Title/Meta Optimization",
            score=title_score,
            weight=self.scoring_weights['title_meta_optimization'],
            max_score=self.scoring_weights['title_meta_optimization'],
            feedback=self._get_title_meta_feedback(article, title_score)
        ))
       
        # 2. Keyword Integration (25 points - increased)
        keyword_score = self._evaluate_keyword_integration(article)
        metrics.append(SEOMetric(
            name="Keyword Integration",
            score=keyword_score,
            weight=self.scoring_weights['keyword_integration'],
            max_score=self.scoring_weights['keyword_integration'],
            feedback=self._get_keyword_feedback(article, keyword_score)
        ))
       
        # 3. Service + Location Keywords (20 points)
        location_score = self._evaluate_location_keywords(article)
        metrics.append(SEOMetric(
            name="Service + Location Keywords",
            score=location_score,
            weight=self.scoring_weights['service_location_keywords'],
            max_score=self.scoring_weights['service_location_keywords'],
            feedback=self._get_location_feedback(article, location_score)
        ))
       
        # 4. Heading Structure (10 points)
        heading_score = self._evaluate_heading_structure(article)
        metrics.append(SEOMetric(
            name="Heading Structure",
            score=heading_score,
            weight=self.scoring_weights['heading_structure'],
            max_score=self.scoring_weights['heading_structure'],
            feedback=self._get_heading_feedback(article, heading_score)
        ))
       
        # 5. Word Count (10 points)
        word_count_score = self._evaluate_word_count(article)
        metrics.append(SEOMetric(
            name="Word Count",
            score=word_count_score,
            weight=self.scoring_weights['word_count'],
            max_score=self.scoring_weights['word_count'],
            feedback=self._get_word_count_feedback(article, word_count_score)
        ))
       
        # 6. Readability & Engagement (10 points)
        readability_score = self._evaluate_readability(article)
        metrics.append(SEOMetric(
            name="Readability & Engagement",
            score=readability_score,
            weight=self.scoring_weights['readability_engagement'],
            max_score=self.scoring_weights['readability_engagement'],
            feedback=self._get_readability_feedback(article, readability_score)
        ))
       
        # 7. FAQ Section (5 points)
        faq_score = self._evaluate_faq_section(article)
        metrics.append(SEOMetric(
            name="FAQ Section",
            score=faq_score,
            weight=self.scoring_weights['faq_section'],
            max_score=self.scoring_weights['faq_section'],
            feedback=self._get_faq_feedback(article, faq_score)
        ))
       
        # 8. Internal Linking (5 points)
        internal_link_score = self._evaluate_internal_links(article)
        metrics.append(SEOMetric(
            name="Internal Linking",
            score=internal_link_score,
            weight=self.scoring_weights['internal_linking'],
            max_score=self.scoring_weights['internal_linking'],
            feedback=self._get_internal_link_feedback(article, internal_link_score)
        ))
       
        # Calculate overall score
        overall_score = sum(metric.score for metric in metrics)
        passed = overall_score >= Config.SEO_THRESHOLD
       
        # Generate improvement suggestions
        improvement_suggestions = []
        for metric in metrics:
            if metric.score < metric.max_score * 0.8:  # Less than 80% of max score
                improvement_suggestions.append(metric.feedback)
       
        return SEOReport(
            overall_score=overall_score,
            metrics=metrics,
            passed=passed,
            improvement_suggestions=improvement_suggestions,
            iteration_number=iteration_number
        )
       
    def _evaluate_title_meta(self, article: ArticleDraft) -> int:
        """Evaluate title and meta optimization (15 points)"""
        score = 0
        meta = article.metadata
       
        # Title length check (3 points)
        if len(meta.title) <= 60:
            score += 3
           
        # Meta description length (3 points)
        if len(meta.description) <= 156:
            score += 3
           
        # Keyword in title (4 points)
        title_lower = meta.title.lower()
        keyword_found = any(keyword.lower() in title_lower for keyword in Config.PRIMARY_KEYWORDS[:5])
        if keyword_found:
            score += 4
           
        # Location in title/meta (3 points)
        location_found = "ahmedabad" in title_lower or "ahmedabad" in meta.description.lower()
        if location_found:
            score += 3
           
        # URL slug optimization (2 points)
        if len(meta.url_slug) <= 60 and "-" in meta.url_slug:
            score += 2
           
        return score
       
    def _evaluate_keyword_integration(self, article: ArticleDraft) -> int:
        """Evaluate keyword integration (25 points)"""
        score = 0
        content_lower = article.content_html.lower()
       
        # Primary keyword usage (12 points - adjusted)
        primary_keywords_found = 0
        for keyword in Config.PRIMARY_KEYWORDS:
            if keyword.lower() in content_lower:
                primary_keywords_found += 1
               
        score += min(12, primary_keywords_found * 2)
       
        # Keyword density check (7 points) - should be 1-3%
        total_words = article.word_count
        if total_words > 0:
            keyword_occurrences = sum(content_lower.count(kw.lower()) for kw in Config.PRIMARY_KEYWORDS)
            density = (keyword_occurrences / total_words) * 100
           
            if 1 <= density <= 3:
                score += 7
            elif density > 0:
                score += 3
               
        # Natural integration (6 points) - check for keyword stuffing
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
        """Evaluate service + location keyword coverage (20 points)"""
        score = 0
        content_lower = article.content_html.lower()
       
        # Ahmedabad mentions (8 points)
        ahmedabad_count = content_lower.count("ahmedabad")
        if ahmedabad_count >= 3:
            score += 8
        elif ahmedabad_count >= 2:
            score += 6
        elif ahmedabad_count >= 1:
            score += 4
           
        # Service-location combinations (7 points)
        service_location_phrases = [
            "catering services in ahmedabad",
            "caterers in ahmedabad",
            "wedding catering ahmedabad",
            "corporate catering ahmedabad"
        ]
       
        found_combinations = sum(1 for phrase in service_location_phrases if phrase in content_lower)
        score += min(7, found_combinations * 2)
       
        # Event-specific location keywords (5 points)
        event_location_found = 0
        for event in Config.EVENT_KEYWORDS[:3]:
            if f"{event.lower()}" in content_lower and "ahmedabad" in content_lower:
                event_location_found += 1
               
        score += min(5, event_location_found * 2)
       
        return min(20, score)
       
    def _evaluate_heading_structure(self, article: ArticleDraft) -> int:
        """Evaluate heading structure (10 points)"""
        score = 0
        content = article.content_html
       
        # H1 tag presence (2 points)
        if '<h1' in content:
            score += 2
           
        # H2 tags (4 points)
        h2_count = content.count('<h2')
        if h2_count >= 3:
            score += 4
        elif h2_count >= 2:
            score += 3
        elif h2_count >= 1:
            score += 2
           
        # H3 tags (2 points)
        h3_count = content.count('<h3')
        if h3_count >= 2:
            score += 2
        elif h3_count >= 1:
            score += 1
           
        # Keywords in headings (2 points)
        heading_content = ""
        for match in re.finditer(r'<h[1-6][^>]*>(.*?)</h[1-6]>', content, re.IGNORECASE):
            heading_content += match.group(1).lower() + " "
           
        keyword_in_headings = any(kw.lower() in heading_content for kw in Config.PRIMARY_KEYWORDS[:5])
        if keyword_in_headings:
            score += 2
           
        return min(10, score)
       
    def _evaluate_word_count(self, article: ArticleDraft) -> int:
        """Evaluate word count (10 points)"""
        word_count = article.word_count
       
        if Config.MIN_WORD_COUNT <= word_count <= Config.MAX_WORD_COUNT:
            return 10
        elif word_count >= Config.MIN_WORD_COUNT * 0.9:  # 90% of minimum
            return 8
        elif word_count >= Config.MIN_WORD_COUNT * 0.8:  # 80% of minimum
            return 6
        elif word_count >= Config.MIN_WORD_COUNT * 0.7:  # 70% of minimum
            return 4
        else:
            return 2
           
    def _evaluate_readability(self, article: ArticleDraft) -> int:
        """Evaluate readability and engagement (10 points)"""
        score = 0
        content = article.content_html
        text_content = re.sub(r'<[^>]+>', ' ', content)
       
        # Paragraph structure (3 points)
        paragraphs = content.count('<p>')
        if paragraphs >= 5:
            score += 3
        elif paragraphs >= 3:
            score += 2
        elif paragraphs >= 1:
            score += 1
           
        # Lists presence (2 points)
        if '<ul>' in content or '<ol>' in content:
            score += 2
           
        # Average sentence length (3 points) - aim for 15-20 words
        sentences = re.split(r'[.!?]+', text_content)
        if sentences:
            avg_sentence_length = sum(len(s.split()) for s in sentences if s.strip()) / len([s for s in sentences if s.strip()])
            if 12 <= avg_sentence_length <= 22:
                score += 3
            elif 10 <= avg_sentence_length <= 25:
                score += 2
            else:
                score += 1
               
        # Engagement elements (2 points)
        engagement_indicators = ['call', 'contact', 'book', 'discover', 'experience', 'premium', 'luxury']
        engagement_found = sum(1 for indicator in engagement_indicators if indicator in text_content.lower())
        if engagement_found >= 3:
            score += 2
        elif engagement_found >= 1:
            score += 1
           
        return min(10, score)
       
    def _evaluate_faq_section(self, article: ArticleDraft) -> int:
        """Evaluate FAQ section presence and quality (5 points)"""
        faq_content = article.faq_section.lower()
       
        if not faq_content or len(faq_content.strip()) < 50:
            return 0
           
        score = 0
       
        # FAQ section exists (2 points)
        if 'faq' in faq_content or 'question' in faq_content:
            score += 2
           
        # Multiple questions (2 points)
        question_count = faq_content.count('?')
        if question_count >= 3:
            score += 2
        elif question_count >= 1:
            score += 1
           
        # Catering-related questions (1 point)
        catering_terms = ['catering', 'event', 'wedding', 'menu', 'ahmedabad']
        if any(term in faq_content for term in catering_terms):
            score += 1
           
        return min(5, score)
       
    def _evaluate_internal_links(self, article: ArticleDraft) -> int:
        """Evaluate internal linking (5 points)"""
        links = article.internal_links
       
        if len(links) >= 2:
            return 5
        elif len(links) >= 1:
            return 3
        else:
            return 0
           
    # Feedback methods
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

# Internal Linking Algorithm
class InternalLinkingService:
    def __init__(self, csv_manager: CSVManager, vector_store: VectorStoreManager):
        self.csv_manager = csv_manager
        self.vector_store = vector_store
       
    def add_internal_links(self, article: ArticleDraft) -> ArticleDraft:
        """Add relevant internal links to the article"""
       
        # Get text content for similarity search
        text_content = re.sub(r'<[^>]+>', ' ', article.content_html)
       
        # Find similar articles
        similar_articles = self.vector_store.find_similar_articles(text_content, k=8)
        logger.info(f"Internal linking: got {len(similar_articles)} similar candidates")
       
        if not similar_articles:
            return article
           
        # Get full article details from CSV
        all_articles = self.csv_manager.get_all_articles()
        logger.info(f"Internal linking: CSV has {len(all_articles)} saved articles")
        article_lookup = {art['article_id']: art for art in all_articles}  # Use article_id for lookup
       
        # Select top 2 most relevant links
        internal_links = []
        matched = 0
        for similar in similar_articles[:3]:
            article_id = (similar.get('article_id') or '').strip()
            if article_id and article_id in article_lookup:
                target_article = article_lookup[article_id]
                
                # Create keyword-rich anchor text
                anchor_text = self._generate_anchor_text(target_article, similar)
                
                internal_links.append(InternalLink(
                    anchor_text=anchor_text,
                    target_url=target_article['url'],
                    relevance_score=similar['relevance_score']
                ))
                matched += 1
        logger.info(f"Internal linking: matched {matched} candidates against CSV by article_id")
        if matched == 0 and similar_articles:
            # Fallback: try title-based match (handles older vectors without article_id in metadata)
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

        # FINAL FALLBACK: If CSV is empty (fresh run) but we have similar candidates, synthesize URLs from titles
        if not internal_links and similar_articles and len(all_articles) == 0:
            synthesized = 0
            for similar in similar_articles[:2]:
                title = (similar.get('title') or '').strip()
                if not title:
                    continue
                # Create a slug similar to metadata.canonical_url logic
                slug = re.sub(r'[^a-zA-Z0-9\- ]', '', title).strip().lower().replace(' ', '-')[:50]
                target_url = f"https://example-catering.com/blog/{slug}"
                anchor_text = self._generate_anchor_text({'title': title}, similar)
                internal_links.append(InternalLink(
                    anchor_text=anchor_text,
                    target_url=target_url,
                    relevance_score=similar['relevance_score']
                ))
                synthesized += 1
            logger.info(f"Internal linking: CSV empty; synthesized {synthesized} link(s) from titles")
       
        # Insert links into content
        if internal_links:
            article.content_html = self._insert_links_into_content(
                article.content_html, internal_links
            )
            article.internal_links = internal_links
        
        return article
       
    def _generate_anchor_text(self, target_article: Dict, similarity_info: Dict) -> str:
        """Generate keyword-rich anchor text for internal links"""
        title = target_article['title']
       
        # Extract key catering terms from title
        catering_terms = []
        for keyword in Config.PRIMARY_KEYWORDS:
            if keyword.lower() in title.lower():
                catering_terms.append(keyword.lower())
               
        if catering_terms:
            # Use most relevant catering term
            return f"{catering_terms[0]} in Ahmedabad"
        else:
            # Fallback to shortened title
            return title[:50] + "..." if len(title) > 50 else title
           
    def _insert_links_into_content(self, content: str, links: List[InternalLink]) -> str:
        """Insert internal links into HTML content"""
       
        # Simple insertion strategy: add links in appropriate paragraphs (DOTALL to match across lines)
        para_pattern = re.compile(r'(<p[^>]*>.*?</p>)', re.IGNORECASE | re.DOTALL)
        paragraphs = para_pattern.split(content)
       
        link_inserted = 0
        for i, para in enumerate(paragraphs):
            if '<p' in para and link_inserted < len(links):
                link = links[link_inserted]
               
                # Insert link at the end of paragraph
                link_html = f' <a href="{link.target_url}" title="{link.anchor_text}">{link.anchor_text}</a>'
               
                if '</p>' in para:
                    paragraphs[i] = para.replace('</p>', f'{link_html}.</p>')
                    link_inserted += 1
        # If no <p> tags matched (or none replaced), append links at the end as a fallback
        if link_inserted == 0 and links:
            tail = "\n" + " ".join(
                [f'<a href="{l.target_url}" title="{l.anchor_text}">{l.anchor_text}</a>' for l in links]
            )
            return content + tail
        return ''.join(paragraphs)

# Main Orchestrator
class BlogGeneratorOrchestrator:
    def __init__(self):
        self.csv_manager = CSVManager()
        self.vector_store = VectorStoreManager(Config.VECTOR_STORE_PATH)
        self.content_generator = ContentGeneratorAgent()
        self.seo_evaluator = SEOEvaluatorAgent()
        self.internal_linking = InternalLinkingService(self.csv_manager, self.vector_store)

    # --- Scraped data integrations ---
    def _load_scraped_keywords(self, top_n: int = 50) -> List[str]:
        """Load top keywords from SCRAPED_KEYWORDS_CSV aggregated across pages.
        Keeps the user's hardcoded keywords primary by only returning extras here.
        """
        path = Config.SCRAPED_KEYWORDS_CSV
        if not os.path.exists(path):
            logger.warning(f"Scraped keywords CSV not found at {path}")
            return []
        try:
            # Track totals and metadata per normalized keyword
            totals: Dict[str, int] = {}
            display_kw: Dict[str, str] = {}  # preserve a representative casing
            has_entity: Dict[str, bool] = {}
            is_location: Dict[str, bool] = {}

            # Whitelist of Indian locations to always keep (proper nouns)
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
                # If the file has a header, DictReader will use it; otherwise we try default order
                # Expected columns: keyword,frequency,source_url,website,date_scraped[, category]
                for row in reader:
                    kw = (row.get('keyword') or '').strip()
                    if not kw:
                        continue
                    try:
                        freq = int(float(row.get('frequency', '1')))
                    except Exception:
                        freq = 1
                    # Normalize
                    k_norm = re.sub(r"\s+", " ", kw).strip().lower()
                    # Track representative display value
                    if k_norm not in display_kw:
                        display_kw[k_norm] = kw
                    # Aggregate total by normalized keyword across all pages
                    totals[k_norm] = totals.get(k_norm, 0) + freq
                    # Category-aware flags, if present
                    cat = (row.get('category') or '').strip().lower()
                    if cat == 'entity':
                        has_entity[k_norm] = True
                    # Location whitelist flag
                    if (k_norm in location_whitelist) or any(city in k_norm for city in location_whitelist):
                        is_location[k_norm] = True

            # Apply thresholds:
            # - keep if total freq >= 3 (general)
            # - OR if marked as entity (from CSV) and freq >= 1
            # - OR if keyword is a known location (proper noun) regardless of freq
            filtered = {}
            for k_norm, total in totals.items():
                if total >= 3 or has_entity.get(k_norm, False) or is_location.get(k_norm, False):
                    # Also ignore extremely short tokens
                    if len(k_norm) >= 2:
                        filtered[k_norm] = total

            # Sort by total frequency desc and return top_n unique keywords with display casing
            sorted_kws = sorted(filtered.items(), key=lambda x: x[1], reverse=True)
            result = [display_kw[k] for k, _ in sorted_kws[:top_n]]
            return result
        except Exception as e:
            logger.error(f"Failed to load scraped keywords: {e}")
            return []

    def _load_scraped_titles(self, max_titles: int = 20) -> List[str]:
        """Load unique titles from SCRAPED_TITLES_CSV for generation input."""
        path = Config.SCRAPED_TITLES_CSV
        if not os.path.exists(path):
            logger.warning(f"Scraped titles CSV not found at {path}")
            return []
        try:
            titles: List[str] = []
            seen = set()
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, fieldnames=None)
                # Expected columns: title,date,source_url,website,date_scraped
                for row in reader:
                    t = (row.get('title') or '').strip().strip('"')
                    if not t:
                        # Try first column if missing header mapping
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
        """Expand keyword list without LLM using temp2.aggregate_related_keywords().
        Returns a deduplicated list of suggestions.
        """
        try:
            # Import lazily to avoid hard dependency at module import time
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
        """Keep keywords Ahmedabad-centric by removing other city/country mentions.
        - Removes references to Indian cities and 'India' except 'Ahmedabad'.
        - Preserves general catering terms.
        """
        if not keywords:
            return []
        banned_locations = {
            # country
            "india",
            # cities (keep 'ahmedabad')
            "delhi","new delhi","gurgaon","gurugram","noida","ncr","mumbai","bombay",
            "pune","bengaluru","bangalore","hyderabad","chennai","kolkata","calcutta",
            "jaipur","ahmednagar","surat","vadodara","baroda","indore","bhopal",
            "lucknow","kanpur","chandigarh","mohali","zirakpur","kochi","cochin","nagpur",
            "patna","ranchi","visakhapatnam","vizag","coimbatore","thane","ghaziabad",
            "faridabad","meerut","rajkot","kozhikode","secunderabad"
        }
        def is_allowed(kw: str) -> bool:
            k = kw.lower()
            # allow if mentions ahmedabad
            if "ahmedabad" in k:
                return True
            # block if contains any banned location token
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
        """Replace any city mention in the title with 'Ahmedabad' to enforce location focus.
        Matches common Indian city names case-insensitively and replaces whole words only.
        """
        if not title:
            return title
        cities = [
            "Delhi", "New Delhi", "Gurgaon", "Gurugram", "Noida", "NCR", "Mumbai", "Bombay",
            "Pune", "Bengaluru", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Calcutta",
            "Jaipur", "Ahmednagar", "Surat", "Vadodara", "Baroda", "Indore", "Bhopal",
            "Lucknow", "Kanpur", "Chandigarh", "Mohali", "Zirakpur", "Kochi", "Cochin",
            "Nagpur", "Patna", "Ranchi", "Visakhapatnam", "Vizag", "Coimbatore", "Thane",
            "Ghaziabad", "Faridabad", "Meerut", "Rajkot", "Vadodara", "Kozhikode",
            "Secunderabad", "Ahmedabad City"  # cover variants
        ]
        # Use proper word boundaries so only standalone city names are replaced
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, cities)) + r")\b", flags=re.IGNORECASE)
        return pattern.sub("Ahmedabad", title)

    def _generate_one_title(self, t: str, merged_keywords: List[str]) -> Tuple[str, int]:
        """Generate a single article for title t and return (title, seo_score).
        Exceptions are propagated to the caller for handling.
        """
        logger.info(f"🚀 Starting generation for: {t}")
        article, report = self.generate_blog(t, target_keywords=merged_keywords)
        logger.info(f"✅ Completed generation for: {t} with SEO score {report.overall_score}/100")
        return t, report.overall_score

    def generate_from_scraped_data(self, run_scrape: bool = False, max_articles: int = 10, top_keywords: int = 50) -> None:
        """Optionally run web scraping, then use scraped titles as REFERENCE to generate NEW unique titles using LLM.
        The scraped titles are used as inspiration/examples, NOT used directly.
        """
        try:
            if run_scrape:
                try:
                    # Import locally to avoid hard dependency at import-time
                    import web_scrapping  # type: ignore
                    logger.info("Running web scraper to refresh CSVs...")
                    web_scrapping.scrape_fossetta()
                except Exception as e:
                    logger.warning(f"Web scraping step failed or not available: {e}")

            # Load scraped titles as REFERENCE/INSPIRATION for LLM
            scraped_titles_reference = self._load_scraped_titles(max_titles=50)  # Load more for better reference
            if not scraped_titles_reference:
                logger.warning("No scraped titles found for reference, using default examples")
                scraped_titles_reference = []
            
            # Normalize scraped titles to Ahmedabad for reference
            normalized_reference = []
            for t in scraped_titles_reference[:20]:  # Use top 20 as examples
                nt = self._normalize_title_location(t)
                normalized_reference.append(nt)
            
            logger.info(f"Using {len(normalized_reference)} scraped titles as reference for LLM")
            print(f"\n📚 Using {len(normalized_reference)} scraped titles as inspiration...")
            
            # Generate NEW unique titles using LLM with scraped titles as reference
            print(f"🤖 Generating {max_articles} NEW unique titles using AI...")
            titles = self.content_generator.generate_titles_with_reference(
                num=max_articles,
                reference_titles=normalized_reference
            )
            
            # CRITICAL: Filter out already-generated articles to avoid duplicates
            existing_articles = self.csv_manager.get_all_articles()
            existing_titles_lower = {art['title'].lower().strip() for art in existing_articles}
            logger.info(f"Found {len(existing_titles_lower)} existing articles in database")
            
            new_titles = []
            skipped_count = 0
            for t in titles:
                if t.lower().strip() not in existing_titles_lower:
                    new_titles.append(t)
                else:
                    skipped_count += 1
                    logger.info(f"⏭️  Skipping already-generated article: {t}")
            
            titles = new_titles
            logger.info(f"✅ After filtering: {len(titles)} new titles to generate, {skipped_count} skipped (already exist)")
            print(f"\n📊 Found {len(titles)} new titles to generate ({skipped_count} already exist, skipped)")
            
            if not titles:
                print("⚠️  All titles have already been generated! No new articles to create.")
                print("💡 Tip: Run option 3 (with scraping) to get fresh titles, or use option 1 to enter custom titles.")
                return

            scraped_kws = self._load_scraped_keywords(top_n=top_keywords)
            # Keep user's important keywords first
            base_keywords = Config.PRIMARY_KEYWORDS + Config.LOCATION_KEYWORDS + Config.EVENT_KEYWORDS
            # Non-LLM expansion to boost keyword volume without API usage
            expanded_kws = self._expand_keywords_non_llm(
                seeds=Config.PRIMARY_KEYWORDS + Config.EVENT_KEYWORDS,
                location="Ahmedabad",
                num_total=top_keywords
            )
            # Merge in order of priority: base -> scraped -> expanded
            merged_keywords = list(dict.fromkeys(base_keywords + scraped_kws + expanded_kws))  # preserve order, dedup
            # Enforce Ahmedabad-centric keywords (drop other cities/country terms)
            merged_keywords = self._filter_keywords_to_ahmedabad(merged_keywords)

            # Batched concurrent generation
            batch_size = 50
            workers = 6  # 5–8 recommended
            total = len(titles)
            batch_count = (total + batch_size - 1) // batch_size
            for b in range(batch_count):
                start = b * batch_size
                end = min(start + batch_size, total)
                batch = titles[start:end]
                print(f"\n🚀 Processing batch {b+1}/{batch_count} with {len(batch)} titles...")

                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_title = {
                        executor.submit(self._generate_one_title, t, merged_keywords): t
                        for t in batch
                    }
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
       
    def generate_blog(self, title: str, reference_text: str = "",
                     target_keywords: List[str] = None) -> Tuple[ArticleDraft, SEOReport]:
        """Main blog generation workflow with iterative improvement"""
       
        if not title or not isinstance(title, str) or len(title.strip()) == 0:
            logger.error(f"Invalid title provided: {title}")
            raise ValueError("Title must be a non-empty string")
       
        # Normalize any city mentions in the provided title to enforce Ahmedabad focus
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
        feedback_text = reference_text  # Initialize feedback text
       
        for iteration in range(1, Config.MAX_ITERATIONS + 1):
            logger.info(f"Generation iteration {iteration}/{Config.MAX_ITERATIONS}")
           
            try:
                # Generate content
                logger.info(f"Generating content for: {title}")
                article = self.content_generator.generate_article(
                    title=title,
                    reference_text=feedback_text,
                    target_keywords=target_keywords
                )
                logger.info(f"Content generated successfully. Title: {article.title}")
               
                # Add internal links
                logger.info("Adding internal links...")
                article = self.internal_linking.add_internal_links(article)
                logger.info(f"Internal links added. Count: {len(article.internal_links)}")
               
                # Evaluate SEO
                logger.info("Starting SEO evaluation...")
                seo_report = self.seo_evaluator.evaluate_article(article, iteration)
                logger.info(f"SEO evaluation completed successfully")
               
                logger.info(f"Iteration {iteration} SEO Score: {seo_report.overall_score}/100")
               
                # Track best version
                if seo_report.overall_score > best_score:
                    best_article = article
                    best_score = seo_report.overall_score
                   
                # Check if we've reached the threshold AND word count is acceptable
                word_count_ok = Config.MIN_WORD_COUNT <= article.word_count <= Config.MAX_WORD_COUNT
                if seo_report.passed and word_count_ok:
                    logger.info(f"SEO threshold reached! Final score: {seo_report.overall_score}, Word count: {article.word_count}")
                    break
                elif seo_report.passed and not word_count_ok:
                    logger.info(f"SEO passed but word count {article.word_count} outside range {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT}")
                    feedback_text += f"\n\nIMPORTANT: Adjust word count to be between {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT} words. Current: {article.word_count}"
                   
                # Provide constructive feedback for next iteration
                if iteration < Config.MAX_ITERATIONS:
                    # Only provide feedback if this iteration didn't meet the threshold
                    if not seo_report.passed or not word_count_ok:
                        feedback_text += f"\n\nIteration {iteration} Score: {seo_report.overall_score}%. IMPROVE THESE AREAS:"
                        for suggestion in seo_report.improvement_suggestions:
                            feedback_text += f"\n- {suggestion}"
                        
                        # Add specific improvement instructions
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
                import traceback
                logger.error(f"Full traceback: {traceback.format_exc()}")
                continue
               
        # Check if best article meets minimum requirements
        if best_article:
            final_report = self.seo_evaluator.evaluate_article(best_article, iteration)
            
            # Only save if it meets both SEO threshold and word count requirements
            word_count_ok = Config.MIN_WORD_COUNT <= best_article.word_count <= Config.MAX_WORD_COUNT
            logger.info(f"📊 Final check - SEO: {final_report.overall_score}/{Config.SEO_THRESHOLD}, Word count: {best_article.word_count} ({Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT})")
            if final_report.overall_score >= Config.SEO_THRESHOLD and word_count_ok:
                # Generate short description
                full_content = best_article.content_html + best_article.faq_section
                short_description = self.content_generator.generate_short_description(full_content)
               
                article_id = self.csv_manager.save_article(best_article, short_description)
                self.vector_store.add_article(best_article, article_id)
               
                # Ensure output directory exists (used for JSON output below)
                os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
                
                # Save metadata to metadata folder (HTML meta tags format)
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
               
                # Save report to report folder
                os.makedirs(Config.REPORT_DIR, exist_ok=True)
                report_filename = re.sub(r'[^a-zA-Z0-9 ]', '', best_article.title).replace(' ', '_') + '_report.txt'
                with open(os.path.join(Config.REPORT_DIR, report_filename), 'w') as f:
                    f.write(self._generate_seo_report_text(final_report, best_article))

                # Also save a JSON file in the requested format next to the TXT
                try:
                    base_name = re.sub(r'[^a-zA-Z0-9 ]', '', best_article.title).replace(' ', '_')
                    json_filename = base_name + '.json'
                    combined_html = f"{best_article.content_html}\n{best_article.faq_section}"
                    # Remove ** markers from all output fields
                    json_payload = {
                        "title": best_article.title.replace('**', '').strip(),
                        "generated_time": str(best_article.generated_at.strftime('%Y-%m-%d %H:%M:%S')),
                        "meta_description": best_article.metadata.description.replace('**', '').strip(),
                        "article_content": combined_html.replace('**', '').strip(),
                        "image_path": "",
                        "image_description": "",
                        "excerpt": short_description.replace('**', '').strip(),
                        "category": "Catering",
                        "keywords": best_article.metadata.keywords[:10],  # Limit to top 10 keywords
                    }
                    with open(os.path.join(Config.OUTPUT_DIR, json_filename), 'w') as jf:
                        json.dump(json_payload, jf, ensure_ascii=False, indent=2)
                except Exception as e:
                    logger.warning(f"Failed to write JSON output: {e}")
               
                logger.info(f"✅ Blog generation completed and SAVED. Final SEO score: {final_report.overall_score}")
                print(f"💾 Article saved: {best_article.title}")
                return best_article, final_report
            else:
                error_msg = ""
                if final_report.overall_score < Config.SEO_THRESHOLD:
                    error_msg = f"❌ Article NOT SAVED - Failed SEO threshold: {final_report.overall_score}% < {Config.SEO_THRESHOLD}%"
                elif not word_count_ok:
                    error_msg = f"❌ Article NOT SAVED - Failed word count: {best_article.word_count} words (required: {Config.MIN_WORD_COUNT}-{Config.MAX_WORD_COUNT})"
                logger.warning(error_msg)
                print(error_msg)
                raise Exception(error_msg)
        else:
            error_msg = "Failed to generate any valid article"
            logger.error(error_msg)
            raise Exception(error_msg)
           
    def _generate_seo_report_text(self, report: SEOReport, article: ArticleDraft) -> str:
        """Convert SEOReport to text for saving with additional metadata"""
        text = f"SEO PERFORMANCE REPORT\n"
        text += f"{'='*50}\n\n"
        
        # Article Information
        text += f"ARTICLE INFORMATION:\n"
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
        
        # SEO Performance
        text += f"SEO PERFORMANCE:\n"
        text += f"Overall SEO Score: {report.overall_score}/100\n"
        text += f"Passed Threshold: {report.passed}\n"
        text += f"Iteration Number: {report.iteration_number}\n\n"
        
        text += f"DETAILED METRICS:\n"
        for metric in report.metrics:
            text += f"- {metric.name}: {metric.score}/{metric.max_score} (Weight: {metric.weight})\n"
            text += f"  Feedback: {metric.feedback}\n\n"
        
        if report.improvement_suggestions:
            text += f"IMPROVEMENT SUGGESTIONS:\n"
            for suggestion in report.improvement_suggestions:
                text += f"- {suggestion}\n"
        
        return text
           
    def generate_batch_articles(self, num_titles: int = 10):
        """Generate batch of articles automatically"""
        titles = self.content_generator.generate_titles(num_titles)
        
        # Filter out already-generated articles
        existing_articles = self.csv_manager.get_all_articles()
        existing_titles_lower = {art['title'].lower().strip() for art in existing_articles}
        
        new_titles = []
        skipped_count = 0
        for t in titles:
            if t.lower().strip() not in existing_titles_lower:
                new_titles.append(t)
            else:
                skipped_count += 1
                print(f"⏭️  Skipping already-generated: {t}")
        
        print(f"\n📊 {len(new_titles)} new titles to generate, {skipped_count} skipped (already exist)")
        
        if not new_titles:
            print("⚠️  All generated titles already exist! Try generating more titles or use custom titles.")
            return
        
        for i, title in enumerate(new_titles, 1):
            print(f"\nGenerating article {i}/{len(new_titles)}: {title}")
            try:
                article, seo_report = self.generate_blog(title)
                print(f"✅ Successfully generated article: {title}")
                print(f"📊 Final SEO Score: {seo_report.overall_score}/100")
                print(f"📝 Word Count: {article.word_count}")
            except Exception as e:
                logger.error(f"Failed to generate article '{title}': {e}")
                print(f"❌ Failed to generate article '{title}': {e}")
                print(f"⏩ Moving to next article...")
                continue

# CLI Interface and Testing
def main():
    """Main function to run the blog generator"""
   
    # Initialize the orchestrator
    orchestrator = BlogGeneratorOrchestrator()
   
    # Sample blog titles for catering business
    sample_titles = [
        "Best Wedding Catering Services in Ahmedabad - Premium Event Planning",
        "Corporate Catering Solutions for Large Events in Ahmedabad",
        "Outdoor Wedding Catering: Complete Guide for Ahmedabad Couples",
        "Birthday Party Catering Services - Customized Menus in Ahmedabad",
        "Luxury Event Catering: Pan-Indian Cuisines for Grand Weddings"
    ]
   
    print("🍽️ SEO-Optimized Blog Generator for Catering Business")
    print("=" * 60)
   
    while True:
        print("\n📋 Menu Options:")
        print("1. Generate new blog article")
        print("2. Use sample title")
        print("3. Generate 100 articles automatically")
        print("4. Exit")
        print("5. Quick rerun: generate from last-scraped CSVs (skip scraping)")
        print("6. Run scrape (optional) and generate from scraped titles")
       
        choice = input("\nEnter your choice (1-6): ").strip()
       
        if choice == '1':
            title = input("Enter blog title: ").strip()
            if not title:
                print("❌ Title cannot be empty!")
                continue
               
            reference_text = input("Enter reference text (optional): ").strip()
           
            try:
                print(f"\n🚀 Generating blog: '{title}'")
                print("⏳ This may take a few minutes...")
               
                article, seo_report = orchestrator.generate_blog(title, reference_text)
               
                print(f"\n✅ Blog Generation Complete!")
                print(f"📊 Final SEO Score: {seo_report.overall_score}/100")
                print(f"📝 Word Count: {article.word_count}")
                print(f"🔗 Internal Links: {len(article.internal_links)}")
               
                if seo_report.passed:
                    print("🎉 Article passed SEO threshold!")
                else:
                    print("⚠️ Article below SEO threshold")
                   
                # Show improvement suggestions
                if seo_report.improvement_suggestions:
                    print(f"\n💡 Improvement Suggestions:")
                    for suggestion in seo_report.improvement_suggestions[:3]:
                        print(f" • {suggestion}")
                       
                # Ask if user wants to see the content
                show_content = input("\nShow generated content? (y/n): ").strip().lower()
                if show_content == 'y':
                    print("\n" + "="*80)
                    print("GENERATED BLOG CONTENT")
                    print("="*80)
                    print(f"Title: {article.title}")
                    print(f"Meta Description: {article.metadata.description}")
                    print(f"URL Slug: {article.metadata.url_slug}")
                    print("\nHTML Content:")
                    print(article.content_html)
                    print("\nFAQ Section:")
                    print(article.faq_section)
                    print("="*80)
                   
            except Exception as e:
                print(f"❌ Error generating blog: {e}")
                logger.error(f"Blog generation failed: {e}")
               
        elif choice == '2':
            print(f"\n📝 Sample Titles:")
            for i, title in enumerate(sample_titles, 1):
                print(f"{i}. {title}")
               
            try:
                selection = int(input(f"\nSelect title (1-{len(sample_titles)}): ")) - 1
                if 0 <= selection < len(sample_titles):
                    selected_title = sample_titles[selection]
                    print(f"\n🚀 Generating blog: '{selected_title}'")
                    print("⏳ This may take a few minutes...")
                   
                    article, seo_report = orchestrator.generate_blog(selected_title)
                   
                    print(f"\n✅ Blog Generation Complete!")
                    print(f"📊 Final SEO Score: {seo_report.overall_score}/100")
                   
                else:
                    print("❌ Invalid selection!")
                   
            except (ValueError, Exception) as e:
                print(f"❌ Error: {e}")
               
        elif choice == '3':
            print("\n🚀 Automated generation using fresh scraped data...")
            print("⛏️ Step 1: Run web scraping to refresh titles & keywords CSVs")
            print("🧠 Step 2: Merge scraped keywords (freq ≥ 3) with your hardcoded keywords")
            print("📝 Step 3: Generate articles from the scraped titles")
            print("⏳ This may take a long time and may incur API costs...")
            confirm = input("Continue? (y/n): ").strip().lower()
            if confirm == 'y':
                try:
                    max_articles = input("How many scraped titles to generate? (default 10): ").strip()
                    max_articles = int(max_articles) if max_articles.isdigit() else 10
                    top_keywords = input("How many scraped keywords to merge (default 50): ").strip()
                    top_keywords = int(top_keywords) if top_keywords.isdigit() else 50
                    # Run scraper first, then generate from scraped titles
                    orchestrator.generate_from_scraped_data(run_scrape=True, max_articles=max_articles, top_keywords=top_keywords)
                except Exception as e:
                    print(f"❌ Error: {e}")
            else:
                print("Cancelled.")
           
        elif choice == '4':
            print("\n👋 Thanks for using the Blog Generator!")
            break
        
        elif choice == '5':
            # Quick rerun: use existing CSVs without scraping
            try:
                max_articles = input("How many scraped titles to generate? (default 10): ").strip()
                max_articles = int(max_articles) if max_articles.isdigit() else 10
                top_keywords = input("How many scraped keywords to merge (default 50): ").strip()
                top_keywords = int(top_keywords) if top_keywords.isdigit() else 50
                orchestrator.generate_from_scraped_data(run_scrape=False, max_articles=max_articles, top_keywords=top_keywords)
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '6':
            try:
                run_scrape_ans = input("Run the web scraper first? (y/n): ").strip().lower()
                run_scrape = run_scrape_ans == 'y'
                max_articles = input("How many scraped titles to generate? (default 10): ").strip()
                max_articles = int(max_articles) if max_articles.isdigit() else 10
                top_keywords = input("How many scraped keywords to merge (default 50): ").strip()
                top_keywords = int(top_keywords) if top_keywords.isdigit() else 50
                orchestrator.generate_from_scraped_data(run_scrape=run_scrape, max_articles=max_articles, top_keywords=top_keywords)
            except Exception as e:
                print(f"❌ Error: {e}")
           
        else:
            print("❌ Invalid choice! Please select 1-6.")

if __name__ == "__main__":
    # Set up environment
    try:
        Config.validate_api_key()
    except ValueError as e:
        print(str(e))
        exit(1)
       
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Blog Generator terminated by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"❌ Fatal error: {e}")