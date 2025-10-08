import re
from datetime import datetime
from typing import List, Dict
from pydantic import BaseModel, Field, validator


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
        # Late import to avoid circular import with Config
        from .config import Config
        if not (Config.MIN_WORD_COUNT <= v <= Config.MAX_WORD_COUNT):
            import logging
            logging.getLogger(__name__).warning(f"Word count {v} outside optimal range")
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
