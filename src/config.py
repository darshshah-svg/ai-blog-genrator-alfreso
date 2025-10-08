import os
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Config:
    # API Configuration - Using OpenAI via LiteLLM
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
