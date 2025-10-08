# cSPell:disable 
import time
import logging
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import spacy
from collections import Counter
from urllib.parse import urljoin
import os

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
        
        # Remove scripts, styles, footer, and nav
        for script in soup(["script", "style", "footer", "nav"]):
            script.decompose()
        
        # Extract text from relevant tags for keywords
        text = " ".join([tag.get_text(strip=True) for tag in soup.find_all(["h1", "h2", "h3", "p", "meta"])])
        return text, soup
    except Exception as e:
        logging.error(f"Error scraping {url}: {e}")
        return None, None

# Function to extract keywords
def extract_keywords(text):
    if not text:
        return []
    
    doc = nlp(text.lower())
    # Extract tokens (excluding stop words, punctuation)
    keywords = [token.lemma_ for token in doc if token.is_alpha and not token.is_stop]
    
    # Extract entities (e.g., locations, services)
    entities = [ent.text.lower() for ent in doc.ents if ent.label_ in ["GPE", "ORG", "PRODUCT"]]
    
    # Extract bigrams
    bigrams = [f"{doc[i].text} {doc[i+1].text}" for i in range(len(doc)-1) 
               if not doc[i].is_stop and not doc[i+1].is_stop and doc[i].is_alpha and doc[i+1].is_alpha]
    
    return keywords + entities + bigrams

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
    keyword_counts = Counter(keywords)
    df = pd.DataFrame({
        "keyword": list(keyword_counts.keys()),
        "frequency": list(keyword_counts.values()),
        "source_url": source_url,
        "website": website,
        "date_scraped": pd.Timestamp.now()
    })
    
    # Append to CSV (create if doesn't exist)
    try:
        df.to_csv(keywords_csv, mode='a', header=not os.path.exists(keywords_csv), index=False)
        logging.info(f"Saved keywords to {keywords_csv}")
    except Exception as e:
        logging.error(f"Error saving keywords to CSV: {e}")

# Function to store blog titles in CSV
def store_titles(titles_data, website):
    if not titles_data:
        return
    
    df = pd.DataFrame(titles_data)
    df["website"] = website
    df["date_scraped"] = pd.Timestamp.now()
    
    # Append to CSV (create if doesn't exist)
    try:
        df.to_csv(titles_csv, mode='a', header=not os.path.exists(titles_csv), index=False)
        logging.info(f"Saved titles to {titles_csv}")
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
                keywords = extract_keywords(text)
                store_keywords(keywords, page_url, base_website)
                
                # Extract and store titles
                titles_data = extract_titles(soup, page_url)
                store_titles(titles_data, base_website)
            
            time.sleep(2)  # Respectful delay between pages
        
    finally:
        driver.quit()

if __name__ == "__main__":
    scrape_fossetta()
    print(f"Scraping complete. Keywords stored in {keywords_csv}")