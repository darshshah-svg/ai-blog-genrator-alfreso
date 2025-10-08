# SEO-Optimized Blog Generator for Catering Business

A production-ready, dockerized blog generator that creates SEO-optimized content for catering businesses using AI. The system uses a two-agent iterative workflow to generate high-quality, search-engine-friendly blog articles.

## 🚀 Features

- **AI-Powered Content Generation**: Uses OpenAI GPT models for high-quality content
- **SEO Optimization**: Built-in SEO evaluation and iterative improvement
- **Dockerized Deployment**: Easy deployment on any system with Docker
- **Persistent Storage**: Maintains article database and vector store
- **Interactive CLI**: User-friendly command-line interface
- **Batch Processing**: Generate multiple articles automatically

## 📋 Prerequisites

- Docker and Docker Compose installed on your system
- OpenAI API key (required for content generation)
- At least 4GB RAM for optimal performance

## 🛠️ Quick Start with Docker

### 1. Clone or Download the Project

```bash
# If you have the project files, navigate to the directory
cd "single shot blog genrator"
```

### 2. Set Up Environment Variables

Create or update the `.env` file with your API keys:

```bash
# .env file
OPENAI_API_KEY='your-openai-api-key-here'
GROQ_API_KEY='your-groq-api-key-here'  # Optional alternative
```

### 3. Build and Run with Docker Compose

```bash
# Build and start the container
docker-compose up --build

# Or run in detached mode
docker-compose up -d --build
```

### 4. Alternative: Run with Docker directly

```bash
# Build the image
docker build -t blog-generator .

# Run the container
docker run -it --rm \
  --env-file .env \
  -v $(pwd)/database:/app/database \
  -v $(pwd)/output:/app/output \
  -v $(pwd)/report:/app/report \
  -v $(pwd)/metadata:/app/metadata \
  -v $(pwd)/vector_store:/app/vector_store \
  blog-generator
```

## 🎯 Usage

### Interactive Mode (Default)

When you run the container, you'll see a menu with options:

```
🍽️ SEO-Optimized Blog Generator for Catering Business
============================================================

📋 Menu Options:
1. Generate new blog article
2. Use sample title
3. Generate 100 articles automatically
4. Exit
```

### Batch Mode

To run in batch mode (generate articles automatically):

```bash
docker-compose run blog-generator batch
```

### Custom Commands

```bash
# Run specific commands
docker-compose run blog-generator [command]

# Access container shell
docker-compose run blog-generator bash
```

## 📁 Project Structure

```
single shot blog genrator/
├── temp.py                 # Main application file
├── requirements.txt        # Python dependencies
├── Dockerfile             # Docker configuration
├── docker-compose.yml     # Docker Compose configuration
├── entrypoint.sh          # Container startup script
├── .dockerignore          # Docker build context exclusions
├── .env                   # Environment variables (API keys)
├── event_packages.txt     # Business event packages data
├── database/              # Article database (CSV)
├── output/                # Generated articles
├── report/                # SEO reports
├── metadata/              # Article metadata
└── vector_store/          # Vector embeddings for similarity search
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for content generation | Yes |
| `GROQ_API_KEY` | Alternative API key (optional) | No |

### Volume Mounts

The Docker setup automatically mounts these directories for persistent data:

- `./database` → `/app/database` - Article database
- `./output` → `/app/output` - Generated articles
- `./report` → `/app/report` - SEO reports
- `./metadata` → `/app/metadata` - Article metadata
- `./vector_store` → `/app/vector_store` - Vector embeddings

## 📊 Output Files

### Generated Articles (`/output/`)
- Clean, formatted articles with HTML content
- Meta titles and descriptions
- FAQ sections
- JSON-LD structured data

### SEO Reports (`/report/`)
- Detailed SEO performance metrics
- Improvement suggestions
- Keyword analysis

### Metadata (`/metadata/`)
- HTML meta tags ready for web deployment
- Canonical URLs
- Keyword lists

## 🐳 Docker Commands Reference

```bash
# Build the image
docker-compose build

# Start services
docker-compose up

# Start in background
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f

# Access running container
docker-compose exec blog-generator bash

# Remove everything (including volumes)
docker-compose down -v
```

## 🔍 Troubleshooting

### Common Issues

1. **API Key Not Found**
   ```
   ⚠️ OPENAI_API_KEY not found in environment variables
   ```
   - Ensure your `.env` file contains the correct API key
   - Check that the `.env` file is in the same directory as `docker-compose.yml`

2. **Permission Denied**
   ```
   Permission denied: '/app/output'
   ```
   - The container runs as a non-root user for security
   - Ensure the mounted directories have proper permissions

3. **Out of Memory**
   ```
   Killed (OOM)
   ```
   - Increase Docker memory allocation to at least 4GB
   - Consider reducing batch size for large operations

### Debug Mode

To run with debug information:

```bash
# Enable verbose logging
docker-compose run -e PYTHONPATH=/app blog-generator
```

## 🚀 Production Deployment

For production deployment:

1. **Use a reverse proxy** (nginx, traefik) for web access
2. **Set up monitoring** with health checks
3. **Configure log rotation** for container logs
4. **Use Docker secrets** for API keys instead of environment variables
5. **Set up automated backups** for the database and vector store

### Example Production docker-compose.yml

```yaml
version: '3.8'
services:
  blog-generator:
    build: .
    restart: unless-stopped
    environment:
      - OPENAI_API_KEY_FILE=/run/secrets/openai_key
    secrets:
      - openai_key
    volumes:
      - blog_data:/app/database
      - blog_output:/app/output
    deploy:
      resources:
        limits:
          memory: 4G
        reservations:
          memory: 2G

secrets:
  openai_key:
    external: true

volumes:
  blog_data:
  blog_output:
```

## 📝 License

This project is for internal use. Please ensure you comply with OpenAI's usage policies when using their API.

## 🤝 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review Docker and container logs
3. Ensure all prerequisites are met
4. Verify API key validity and quotas
