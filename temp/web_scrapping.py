# cSPell:disable 
import time
import logging
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import spacy
from collections import Counter
from urllib.parse import urljoin, urlparse
import os
import re

# Setup logging
logging.basicConfig(filename='scraper.log', level=logging.INFO)

# Load Spacy model
nlp = spacy.load("en_core_web_sm")

# Website and pages to scrape
base_website = "https://fossetta.in/blogs"
pages = [
    "https://fossetta.in/blogs",
    "https://fossetta.in/blogs?page=2",
    "https://vishwashcaterers.com/blog",
    "https://www.maharajacaterer.com/category/caterers-in-kolkata/",
    "https://thefoodaffairs.com/blog-standard/page/2/",
    "https://thefoodaffairs.com/blog-standard/",
    "https://baraatcatering.com/blog/page/2/",
    "https://bhandaryskitchen.com/blog-classic/",
    "https://www.prasidhcaterers.com/blog/"

]

# Paths to CSV files
keywords_csv = "/home/harsh/Downloads/Darsh/single shot blog genrator/database/keywords.csv"
titles_csv = "/home/harsh/Downloads/Darsh/single shot blog genrator/database/blog_titles.csv"

# Ensure directory exists
os.makedirs(os.path.dirname(keywords_csv), exist_ok=True)
os.makedirs(os.path.dirname(titles_csv), exist_ok=True)

# --- Helpers: cleaning, normalization, simple site-awareness ---
def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

def _collapse_ws(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()

def _norm_keyword(text: str) -> str:
    # Normalize keyword for deduplication
    return _collapse_ws(text).lower()

def _norm_title(text: str) -> str:
    # Normalize title for deduplication
    return _collapse_ws(text).lower()

def _remove_unwanted(soup: BeautifulSoup) -> None:
    # Remove common noise: scripts/styles/nav/footer (existing) plus cookie/consent banners and hidden nodes
    for sel in [
        "script", "style", "footer", "nav",
        "[id*='cookie']", "[class*='cookie']", "[id*='consent']", "[class*='consent']",
        "[class*='popup']", "[class*='banner']", "[class*='modal']",
    ]:
        for el in soup.select(sel):
            el.decompose()
    # Remove elements hidden via inline style display:none
    for el in soup.select('[style*="display:none"], [style*="visibility:hidden"]'):
        el.decompose()

# Minimal site-aware hooks (can be expanded per domain)
SITE_CONFIG = {
    # example structure for future growth
    # 'example.com': {
    #     'title_selector': 'h2.post-title a',
    #     'date_selector': 'time.published',
    #     'content_selectors': ['h1','h2','h3','p','meta']
    # }
}

# Function to initialize Selenium
def init_selenium():
    options = Options()
    options.add_argument("--headless")  # Run in background
    driver = webdriver.Chrome(options=options)
    return driver

# Function to scrape a single page
def scrape_page(url, driver):
    try:
        driver.get(url)
        time.sleep(2)  # Wait for dynamic content to load
        soup = BeautifulSoup(driver.page_source, "html.parser")

        # Clean unwanted elements (scripts/styles/nav/footer/cookies/hidden)
        _remove_unwanted(soup)

        # Site-aware content selectors
        domain = _domain_of(url)
        cfg = SITE_CONFIG.get(domain, {})
        content_selectors = cfg.get('content_selectors', ["h1", "h2", "h3", "p", "meta"])

        texts = []
        # Prefer CSS selectors when available
        for sel in content_selectors:
            elements = soup.select(sel) if hasattr(soup, 'select') else soup.find_all(sel)
            for el in elements:
                if getattr(el, 'name', '') == 'meta':
                    content = el.get('content')
                    if content:
                        texts.append(content)
                else:
                    t = el.get_text(strip=True)
                    if t:
                        texts.append(t)

        # Collapse whitespace
        text = _collapse_ws(" ".join(texts))
        return text, soup
    except Exception as e:
        logging.error(f"Error scraping {url}: {e}")
        return None, None

# Function to extract keywords
def extract_keywords(text):
    if not text:
        return {"tokens": [], "entities": [], "bigrams": []}

    doc = nlp(text.lower())
    # Extract tokens (excluding stop words, punctuation)
    tokens = [token.lemma_ for token in doc if token.is_alpha and not token.is_stop]

    # Extract entities (e.g., locations, services)
    entities = [ent.text.lower() for ent in doc.ents if ent.label_ in ["GPE", "ORG", "PRODUCT"]]

    # Extract bigrams
    bigrams = [f"{doc[i].text} {doc[i+1].text}" for i in range(len(doc)-1)
               if not doc[i].is_stop and not doc[i+1].is_stop and doc[i].is_alpha and doc[i+1].is_alpha]

    return {"tokens": tokens, "entities": entities, "bigrams": bigrams}

# Function to extract blog titles and dates
def extract_titles(soup, source_url):
    titles_data = []
    # Find blog titles (assuming <h3> tags based on document structure)
    blog_entries = soup.find_all("h3")  # Adjust selector if needed (e.g., soup.find_all("h3", class_="blog-title"))
    for entry in blog_entries:
        title = entry.get_text(strip=True)
        # Find nearby date (assuming it's in a <p> or span after the title; adjust if needed)
        date_elem = entry.find_next_sibling(["p", "span"])  # Or use entry.parent.find("span", class_="date")
        date = date_elem.get_text(strip=True) if date_elem else "N/A"
        titles_data.append({"title": title, "date": date, "source_url": source_url})
    return titles_data

# Function to store keywords in CSV
def store_keywords(keywords, source_url, website):
    # Support both legacy list input and new structured dict input
    if isinstance(keywords, dict):
        tokens = keywords.get("tokens", [])
        entities = keywords.get("entities", [])
        bigrams = keywords.get("bigrams", [])

        # Count each category
        token_counts = Counter(tokens)
        entity_counts = Counter(entities)
        bigram_counts = Counter(bigrams)

        # Apply threshold: keep all tokens/entities (>=1), bigrams require >=2
        filtered_bigram_items = [(k, c) for k, c in bigram_counts.items() if c >= 2]

        # Merge into a single mapping
        merged = {}
        merged.update(token_counts)
        # Combine entities possibly overlapping with tokens by summing
        for k, c in entity_counts.items():
            merged[k] = merged.get(k, 0) + c
        for k, c in filtered_bigram_items:
            merged[k] = merged.get(k, 0) + c

        new_df = pd.DataFrame({
            "keyword": list(merged.keys()),
            "frequency": list(merged.values()),
            "source_url": source_url,
            "website": website,
            "date_scraped": pd.Timestamp.now()
        })
    else:
        # Legacy: list of keywords, no category-specific thresholds possible
        keyword_counts = Counter(keywords)
        new_df = pd.DataFrame({
            "keyword": list(keyword_counts.keys()),
            "frequency": list(keyword_counts.values()),
            "source_url": source_url,
            "website": website,
            "date_scraped": pd.Timestamp.now()
        })

    try:
        # Load existing, if any, tolerate empty/malformed files
        if os.path.exists(keywords_csv):
            try:
                existing = pd.read_csv(keywords_csv)
                # If read produced an empty DF with no columns, normalize it
                if existing.empty and len(existing.columns) == 0:
                    existing = pd.DataFrame(columns=["keyword","frequency","source_url","website","date_scraped"]) 
            except (pd.errors.EmptyDataError, ValueError):
                existing = pd.DataFrame(columns=["keyword","frequency","source_url","website","date_scraped"]) 
        else:
            existing = pd.DataFrame(columns=["keyword","frequency","source_url","website","date_scraped"]) 

        # Normalize key for merge (same/similar by whitespace/lowercase; tokens already lemmatized upstream)
        def add_norm(df):
            df = df.copy()
            df["_k_norm"] = df["keyword"].astype(str).apply(_norm_keyword)
            df["source_url"] = df["source_url"].astype(str)
            df["website"] = df["website"].astype(str)
            return df

        existing = add_norm(existing)
        new_df = add_norm(new_df)

        # Combine and aggregate frequencies by (norm keyword, source_url, website)
        combined = pd.concat([existing, new_df], ignore_index=True)
        # Ensure date_scraped is datetime to allow safe 'max' aggregation
        if "date_scraped" in combined.columns:
            combined["date_scraped"] = pd.to_datetime(combined["date_scraped"], errors="coerce")
        agg = (combined
               .groupby(["_k_norm", "source_url", "website"], as_index=False)
               .agg({
                   "frequency": "sum",
                   # keep a representative keyword string (first occurrence)
                   "keyword": "first",
                   # update timestamp to most recent write
                   "date_scraped": "max"
               }))

        # Drop helper and reorder columns
        result = agg[["keyword", "frequency", "source_url", "website", "date_scraped"]]

        # Filter: keep only keywords with frequency >= 3 (exclude 1 or 2)
        before_rows = len(result)
        result = result[result["frequency"] >= 3].copy()
        filtered_out = before_rows - len(result)
        if filtered_out:
            logging.info(f"Keyword frequency filter: removed {filtered_out} rows with frequency < 3 for source {source_url}")

        # Overwrite the CSV with aggregated results (after filtering)
        result.to_csv(keywords_csv, mode='w', header=True, index=False)
        logging.info(f"Aggregated keywords saved: {len(result)} rows total (source: {source_url})")
    except Exception as e:
        logging.error(f"Error saving keywords to CSV: {e}")

# Function to store blog titles in CSV
def store_titles(titles_data, website):
    if not titles_data:
        return
    
    df = pd.DataFrame(titles_data)
    df["website"] = website
    df["date_scraped"] = pd.Timestamp.now()

    # Deduplicate against existing file on (normalized title, source_url)
    try:
        if os.path.exists(titles_csv):
            try:
                existing = pd.read_csv(titles_csv, usecols=["title", "source_url"]) 
            except (pd.errors.EmptyDataError, ValueError):
                existing = pd.DataFrame(columns=["title", "source_url"]) 
            if existing.empty and len(existing.columns) == 0:
                existing = pd.DataFrame(columns=["title", "source_url"]) 
            existing["_t_norm"] = existing["title"].astype(str).apply(_norm_title)
            existing_set = set(zip(existing["_t_norm"], existing["source_url"].astype(str)))
        else:
            existing_set = set()

        df["_t_norm"] = df["title"].astype(str).apply(_norm_title)
        before = len(df)
        df = df[~df.apply(lambda r: (r["_t_norm"], str(r["source_url"])) in existing_set, axis=1)].copy()
        df.drop(columns=["_t_norm"], inplace=True)
        skipped = before - len(df)
        if skipped:
            logging.info(f"Dedup: skipped {skipped} duplicate title rows")

        # Append to CSV (create if doesn't exist); write header if file missing or empty
        write_header = (not os.path.exists(titles_csv)) or (os.path.getsize(titles_csv) == 0)
        df.to_csv(titles_csv, mode='a', header=write_header, index=False)
        logging.info(f"Saved {len(df)} titles to {titles_csv}")
    except Exception as e:
        logging.error(f"Error saving titles to CSV: {e}")

# Main scraping function
def scrape_fossetta():
    driver = init_selenium()
    try:
        for page_url in pages:
            logging.info(f"Scraping {page_url}")
            text, soup = scrape_page(page_url, driver)
            if text:
                # Extract and store keywords
                keywords_struct = extract_keywords(text)
                store_keywords(keywords_struct, page_url, base_website)
                
                # Extract and store titles
                titles_data = extract_titles(soup, page_url)
                store_titles(titles_data, base_website)
            
            time.sleep(2)  # Respectful delay between pages
        
    finally:
        driver.quit()

if __name__ == "__main__":
    scrape_fossetta()
    print(f"Scraping complete. Keywords stored in {keywords_csv}")
    print(f"Blog titles stored in {titles_csv}")