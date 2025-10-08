#!/bin/bash

# Blog Generator Entrypoint Script
set -e

echo "🍽️ Starting SEO-Optimized Blog Generator for Catering Business"
echo "================================================================"

# Check if API keys are set
if [ -z "$OPENAI_API_KEY" ] && [ -z "$GROQ_API_KEY" ]; then
    echo "❌ Error: No API keys found!"
    echo "Please set either OPENAI_API_KEY or GROQ_API_KEY environment variable"
    exit 1
fi

# Create necessary directories if they don't exist
mkdir -p /app/database /app/output /app/report /app/metadata /app/vector_store

# Check if event_packages.txt exists
if [ ! -f "/app/event_packages.txt" ]; then
    echo "⚠️  Warning: event_packages.txt not found. Creating a default one..."
    cat > /app/event_packages.txt << 'EOF'
# Default Event Packages
Wedding Catering Services
Corporate Event Catering
Birthday Party Catering
Outdoor Event Catering
Luxury Catering Services
EOF
fi

# Display configuration
echo "📋 Configuration:"
echo "   - Working Directory: $(pwd)"
echo "   - Python Version: $(python --version)"
echo "   - API Keys: $([ ! -z "$OPENAI_API_KEY" ] && echo "OpenAI ✓" || echo "OpenAI ✗") $([ ! -z "$GROQ_API_KEY" ] && echo "GROQ ✓" || echo "GROQ ✗")"
echo "   - Event Packages: $([ -f "/app/event_packages.txt" ] && echo "✓" || echo "✗")"

# Check if we should run in interactive mode or batch mode
if [ "$1" = "batch" ]; then
    echo "🚀 Running in batch mode..."
    python temp.py --batch
elif [ "$1" = "web" ]; then
    echo "🌐 Starting web interface..."
    # Future: Start web interface
    echo "Web interface not implemented yet"
    exit 1
else
    echo "🎯 Running in interactive mode..."
    echo "================================================================"
    python temp.py
fi
