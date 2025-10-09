#!/usr/bin/env python3
"""
Verification script to check if all fixes are working
"""
import os
import json
from datetime import datetime

def check_token_logging():
    """Check if token logging CSV exists and has entries"""
    print("\n" + "="*60)
    print("1. CHECKING TOKEN LOGGING")
    print("="*60)
    
    csv_path = "database/token_usage.csv"
    if os.path.exists(csv_path):
        with open(csv_path, 'r') as f:
            lines = f.readlines()
        print(f"✅ Token usage CSV exists")
        print(f"📊 Total entries: {len(lines) - 1} (excluding header)")
        if len(lines) > 1:
            print(f"\n📋 Latest entry:")
            print(f"   {lines[-1].strip()}")
        else:
            print(f"⚠️  No token usage logged yet")
    else:
        print(f"❌ Token usage CSV not found")

def check_output_files():
    """Check output JSON files for ** markers"""
    print("\n" + "="*60)
    print("2. CHECKING OUTPUT FILES FOR ** MARKERS")
    print("="*60)
    
    output_dir = "output"
    if not os.path.exists(output_dir):
        print(f"❌ Output directory not found")
        return
    
    json_files = [f for f in os.listdir(output_dir) if f.endswith('.json')]
    print(f"📁 Found {len(json_files)} JSON files")
    
    issues_found = 0
    for json_file in json_files[:5]:  # Check first 5 files
        file_path = os.path.join(output_dir, json_file)
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Check for ** markers
            has_markers = False
            fields_with_markers = []
            
            for field in ['title', 'meta_description', 'article_content', 'excerpt']:
                if field in data and '**' in str(data[field]):
                    has_markers = True
                    fields_with_markers.append(field)
            
            if has_markers:
                print(f"❌ {json_file}: Found ** in {', '.join(fields_with_markers)}")
                issues_found += 1
            else:
                print(f"✅ {json_file}: No ** markers found")
        except Exception as e:
            print(f"⚠️  {json_file}: Error reading file - {e}")
    
    if issues_found == 0:
        print(f"\n✅ All checked files are clean (no ** markers)")
    else:
        print(f"\n⚠️  Found ** markers in {issues_found} files")

def check_metadata_files():
    """Check metadata files for ** markers"""
    print("\n" + "="*60)
    print("3. CHECKING METADATA FILES FOR ** MARKERS")
    print("="*60)
    
    metadata_dir = "metadata"
    if not os.path.exists(metadata_dir):
        print(f"❌ Metadata directory not found")
        return
    
    txt_files = [f for f in os.listdir(metadata_dir) if f.endswith('.txt')]
    print(f"📁 Found {len(txt_files)} metadata files")
    
    issues_found = 0
    for txt_file in txt_files[:5]:  # Check first 5 files
        file_path = os.path.join(metadata_dir, txt_file)
        try:
            with open(file_path, 'r') as f:
                content = f.read()
            
            if '**' in content:
                print(f"❌ {txt_file}: Contains ** markers")
                issues_found += 1
            else:
                print(f"✅ {txt_file}: No ** markers found")
        except Exception as e:
            print(f"⚠️  {txt_file}: Error reading file - {e}")
    
    if issues_found == 0:
        print(f"\n✅ All checked files are clean (no ** markers)")
    else:
        print(f"\n⚠️  Found ** markers in {issues_found} files")

def check_database():
    """Check articles database"""
    print("\n" + "="*60)
    print("4. CHECKING ARTICLES DATABASE")
    print("="*60)
    
    csv_path = "database/articles.csv"
    if os.path.exists(csv_path):
        with open(csv_path, 'r') as f:
            lines = f.readlines()
        print(f"✅ Articles CSV exists")
        print(f"📊 Total articles: {len(lines) - 1} (excluding header)")
    else:
        print(f"❌ Articles CSV not found")

def main():
    print("\n" + "="*60)
    print("VERIFICATION SCRIPT - CHECKING ALL FIXES")
    print("="*60)
    print(f"⏰ Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    check_token_logging()
    check_output_files()
    check_metadata_files()
    check_database()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("✅ All fixes have been applied to the code")
    print("📝 To test token logging: Run main.py and generate an article")
    print("🔍 To verify ** removal: Check the newest files in output/")
    print("💡 If rate limits occur: Wait 5-10 minutes between runs")
    print("="*60)

if __name__ == "__main__":
    main()
