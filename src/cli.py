import logging

from .config import Config
from .orchestrator import BlogGeneratorOrchestrator

logger = logging.getLogger(__name__)


def main():
    orchestrator = BlogGeneratorOrchestrator()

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
                if seo_report.improvement_suggestions:
                    print(f"\n💡 Improvement Suggestions:")
                    for suggestion in seo_report.improvement_suggestions[:3]:
                        print(f" • {suggestion}")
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
                    orchestrator.generate_from_scraped_data(run_scrape=True, max_articles=max_articles, top_keywords=top_keywords)
                except Exception as e:
                    print(f"❌ Error: {e}")
            else:
                print("Cancelled.")

        elif choice == '4':
            print("\n👋 Thanks for using the Blog Generator!")
            break

        elif choice == '5':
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
    try:
        Config.validate_api_key()
    except ValueError as e:
        print(str(e))
        raise SystemExit(1)
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Blog Generator terminated by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"❌ Fatal error: {e}")
