#!/bin/bash

# Blog Generator Docker Runner Script
set -e

echo "🍽️ Blog Generator Docker Runner"
echo "================================"

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "❌ Error: .env file not found!"
    echo "Please create a .env file with your API keys:"
    echo "OPENAI_API_KEY='your-openai-api-key-here'"
    echo "GROQ_API_KEY='your-groq-api-key-here'"
    exit 1
fi

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Error: Docker is not running!"
    echo "Please start Docker and try again."
    exit 1
fi

# Function to show usage
show_usage() {
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  build     Build the Docker image"
    echo "  run       Run the blog generator interactively"
    echo "  batch     Run in batch mode"
    echo "  shell     Access container shell"
    echo "  logs      Show container logs"
    echo "  stop      Stop running containers"
    echo "  clean     Remove containers and images"
    echo "  help      Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 build     # Build the image"
    echo "  $0 run       # Start interactive mode"
    echo "  $0 batch     # Generate articles automatically"
}

# Parse command
COMMAND=${1:-run}

case $COMMAND in
    "build")
        echo "🔨 Building Docker image..."
        docker-compose build
        echo "✅ Build completed!"
        ;;
    
    "run")
        echo "🚀 Starting blog generator in interactive mode..."
        docker-compose up --build
        ;;
    
    "batch")
        echo "🚀 Starting blog generator in batch mode..."
        docker-compose run --rm blog-generator batch
        ;;
    
    "shell")
        echo "🐚 Accessing container shell..."
        docker-compose run --rm blog-generator bash
        ;;
    
    "logs")
        echo "📋 Showing container logs..."
        docker-compose logs -f
        ;;
    
    "stop")
        echo "🛑 Stopping containers..."
        docker-compose down
        echo "✅ Containers stopped!"
        ;;
    
    "clean")
        echo "🧹 Cleaning up containers and images..."
        docker-compose down -v
        docker rmi $(docker images -q blog-generator* 2>/dev/null) 2>/dev/null || true
        echo "✅ Cleanup completed!"
        ;;
    
    "help"|"-h"|"--help")
        show_usage
        ;;
    
    *)
        echo "❌ Unknown command: $COMMAND"
        echo ""
        show_usage
        exit 1
        ;;
esac
