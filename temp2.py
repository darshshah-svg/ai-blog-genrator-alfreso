# cSPell:disable 
import requests
from bs4 import BeautifulSoup
import argparse
import sys
import os

def get_related_keywords(query, num_results=10):
    """
    Scrapes Google search results for related searches (keywords) based on the query.
    Note: Google may block frequent requests or change HTML structure. Use responsibly
    and consider using official APIs like Google Keyword Planner for production.
    """
    url = "https://www.google.com/search"
    params = {
        'q': query,
        'num': num_results,
        'hl': 'en',   # language hint
        'gl': 'in',   # country hint (adjust as needed)
        'pws': '0',   # disable personalized search
    }
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept-Language': 'en-US,en;q=0.9'
    }
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Error fetching Google results: {e}", file=sys.stderr)
        return []
    
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Look for related searches container. This class may change; inspect Google's HTML if broken.
    related_divs = soup.find_all('div', class_='BNeawe s3v9rd AP7Wnd')
    source = 'scrape-primary'
    
    keywords = []
    for div in related_divs:
        if div.text.strip():
            keywords.append(div.text.strip())
    
    # If no related searches found, try alternative selector (backup for HTML changes)
    if not keywords:
        # Sometimes it's under 'Related searches' heading
        related_heading = soup.find(lambda tag: tag.name in ['h2','div','span'] and tag.get_text(strip=True).lower() == 'related searches')
        if related_heading:
            container = related_heading.find_parent()
            if container:
                links = container.find_all('a')
                keywords = [link.get_text(strip=True) for link in links if link.get_text(strip=True)]
                if keywords:
                    source = 'scrape-fallback'
        
    # Final fallback: use Google Autocomplete suggestions API (JSON)
    if not keywords:
        keywords = get_google_autocomplete_suggestions(query, num_results)
        if keywords:
            source = 'autocomplete'

    limited = keywords[:num_results]
    print(f"Info: related keywords source = {source}; returned = {len(limited)}", flush=True)
    return limited  # Limit to requested number


def get_google_autocomplete_suggestions(query, num_results=10):
    """
    Use Google's public autocomplete endpoint to fetch keyword suggestions.
    This is more stable than scraping HTML and returns JSON.
    """
    url = "https://clients1.google.com/complete/search"
    params = {
        'client': 'firefox',  # returns a simple JSON array
        'q': query,
        'hl': 'en',
        'gl': 'in',
    }
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'application/json',
        'Accept-Language': 'en-US,en;q=0.9',
    }
    try:
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        # Expected format: [query, [suggestion1, suggestion2, ...], ...]
        if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list):
            suggestions = [s for s in data[1] if isinstance(s, str) and s.strip()]
            return suggestions[:num_results]
    except requests.RequestException as e:
        print(f"Autocomplete fallback failed: {e}", file=sys.stderr)
    except ValueError:
        # JSON decode error
        pass
    return []


def aggregate_related_keywords(seeds, location, num_total=10):
    """
    For each seed keyword, fetch related suggestions using the existing
    get_related_keywords() but with a focused query "<seed> in <location>".
    Aggregate unique results across seeds until num_total is reached.
    """
    results = []
    seen = set()
    for seed in seeds:
        query = f"{seed} in {location}"
        print(f"Info: fetching related keywords for seed '{seed}' ...", flush=True)
        kws = get_related_keywords(query, num_total)
        for kw in kws:
            if kw not in seen:
                seen.add(kw)
                results.append(kw)
                if len(results) >= num_total:
                    break
        if len(results) >= num_total:
            break
    return results

def generate_seo_article_outline(main_keyword, related_keywords, business_details):
    """
    Generates a simple SEO-optimized article outline using the keywords and business details.
    This is a basic template; for full content, integrate with an LLM like OpenAI's API.
    """
    outline = f"""
# SEO Article Outline for: {main_keyword}

## Introduction
- Hook: Start with a question or stat related to {main_keyword}.
- Introduce your business: {business_details}.
- Include primary keyword: {main_keyword} naturally.
- Thesis: Explain how your business solves problems in {main_keyword}.

## Section 1: Understanding {related_keywords[0] if related_keywords else 'Key Aspects'}
- Subkeyword: {related_keywords[0] if related_keywords else 'N/A'}.
- Explain benefits for {business_details.split(',')[0]} customers.
- Include internal link opportunity.

## Section 2: {related_keywords[1] if len(related_keywords) > 1 else 'Best Practices'}
- Subkeyword: {related_keywords[1] if len(related_keywords) > 1 else 'N/A'}.
- Provide tips or examples tailored to location: {business_details.split(',')[-1].strip()}.
- Optimize with LSI terms from related searches.

## Section 3: Why Choose Us for {main_keyword}
- Highlight unique selling points from {business_details}.
- Use subkeywords: {', '.join(related_keywords[2:4]) if len(related_keywords) > 3 else 'N/A'}.
- Include testimonials or case studies.

## Conclusion
- Recap {main_keyword}.
- Call to action: Contact us at [business contact] for {related_keywords[-1] if related_keywords else 'services'}.
- Optimize meta description with keywords.

Word count goal: 1500+. Target keywords density: 1-2%.
"""
    return outline

def generate_title_and_summary(main_keyword, related_keywords, business_details, location):
    """
    Generate a concise blog title and a short summary (2-3 sentences).
    - main_keyword: primary focus keyword
    - related_keywords: list of related keywords scraped
    - business_details: business description (e.g., "Plumbing services, located in NYC")
    - location: city/region string
    """
    rk1 = related_keywords[0] if related_keywords else None
    rk2 = related_keywords[1] if len(related_keywords) > 1 else None

    # Normalize location (remove trailing 'city' and title-case)
    loc = location.strip()
    if loc.lower().endswith(' city'):
        loc = loc[:-5].strip()
    loc = loc.title()

    # Helper to sentence-case keyword fragments nicely
    def sentence_case(txt: str) -> str:
        t = txt.strip()
        return t[:1].upper() + t[1:] if t else t

    rk1_clean = sentence_case(rk1) if rk1 else None
    rk2_clean = sentence_case(rk2) if rk2 else None

    # Title aims to include main keyword and normalized location
    title = f"{main_keyword.title()} in {loc} — Quick Guide"

    # Short, friendly summary with light keyword usage
    parts = []
    parts.append(f"Looking for {main_keyword} in {loc}? Here's a quick overview tailored for you.")
    if rk1_clean:
        parts.append(f"We touch on {rk1_clean} and practical tips to help you decide what fits best.")
    if rk2_clean:
        parts.append(f"You'll also find quick insights on {rk2_clean}.")
    parts.append(f"Brought to you by {business_details}.")

    summary = " ".join(parts)
    return title, summary

def main():
    parser = argparse.ArgumentParser(description="SEO Keyword Scraper and Article Outline Generator")
    # CLI args remain defined for future flexibility but are ignored due to hardcoding
    parser.add_argument('--business', required=False)
    parser.add_argument('--location', required=False)
    parser.add_argument('--keywords', required=False)
    parser.add_argument('--num-keywords', type=int, default=None)
    _ = parser.parse_args()

    # Hardcoded inputs per request
    business = "Catering services"
    location = "Ahmedabad"
    initial_keywords = [
        "catering services",
        "wedding catering",
        "corporate catering",
        "luxury catering",
    ]
    # Increase how many related keywords to collect overall
    num_keywords = 30

    print(f"Searching for related keywords for {len(initial_keywords)} seed(s) in {location} ...")
    
    # Fetch per-seed to avoid overly long queries and improve relevance
    related_keywords = aggregate_related_keywords(initial_keywords, location, num_keywords)
    
    if not related_keywords:
        print("No related keywords found. Try a different query or check scraping issues.")
        sys.exit(1)
    
    print("\n=== Related Keywords Found ===")
    for i, kw in enumerate(related_keywords, 1):
        print(f"{i}. {kw}")

    # Save only the related keywords to output/related_keywords.txt (one per line)
    try:
        os.makedirs("output", exist_ok=True)
        out_path = os.path.join("output", "related_keywords.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for kw in related_keywords:
                f.write(kw + "\n")
        print(f"\nInfo: Saved {len(related_keywords)} related keywords to {out_path}")
    except OSError as e:
        print(f"Error writing output file: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()