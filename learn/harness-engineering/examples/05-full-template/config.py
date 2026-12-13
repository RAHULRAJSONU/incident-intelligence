"""
Configuration Management for Production Agent

This module provides configuration management with environment variables and defaults.
"""

import os
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum


class LogLevel(Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class AgentConfig:
    """Configuration for the production agent."""
    
    # Agent settings
    name: str = field(default="ProductionAgent")
    version: str = field(default="1.0.0")
    
    # Model settings
    model_provider: str = field(default="openai")
    model_name: str = field(default="gpt-4")
    max_tokens: int = field(default=4000)
    
    # Rate limiting
    requests_per_second: float = field(default=10.0)
    burst_size: int = field(default=20)
    
    # Context management
    max_context_tokens: int = field(default=4000)
    summary_threshold: int = field(default=3500)
    
    # Reliability
    max_retries: int = field(default=3)
    retry_base_delay: float = field(default=1.0)
    circuit_breaker_threshold: int = field(default=5)
    circuit_breaker_timeout: float = field(default=30.0)
    
    # Logging
    log_level: LogLevel = field(default=LogLevel.INFO)
    log_format: str = field(default="json")
    
    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Create config from environment variables."""
        return cls(
            name=os.getenv("AGENT_NAME", "ProductionAgent"),
            model_provider=os.getenv("MODEL_PROVIDER", "openai"),
            model_name=os.getenv("MODEL_NAME", "gpt-4"),
            requests_per_second=float(os.getenv("REQUESTS_PER_SECOND", "10.0")),
            burst_size=int(os.getenv("BURST_SIZE", "20")),
            max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS", "4000")),
            summary_threshold=int(os.getenv("SUMMARY_THRESHOLD", "3500")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            log_level=LogLevel(os.getenv("LOG_LEVEL", "INFO"))
        )


@dataclass
class MonitoringConfig:
    """Configuration for monitoring."""
    
    # Metrics
    metrics_enabled: bool = field(default=True)
    metrics_interval: int = field(default=60)  # seconds
    
    # Tracing
    tracing_enabled: bool = field(default=True)
    trace_sample_rate: float = field(default=1.0)
    
    # Alerts
    alert_on_failure_rate: float = field(default=0.1)  # 10%
    alert_on_latency_ms: int = field(default=5000)  # 5 seconds
    
    # Logging
    log_retention_days: int = field(default=30)
    
    @classmethod
    def from_env(cls) -> "MonitoringConfig":
        """Create config from environment variables."""
        return cls(
            metrics_enabled=os.getenv("METRICS_ENABLED", "true").lower() == "true",
            tracing_enabled=os.getenv("TRACING_ENABLED", "true").lower() == "true",
            alert_on_failure_rate=float(os.getenv("ALERT_ON_FAILURE_RATE", "0.1")),
            alert_on_latency_ms=int(os.getenv("ALERT_ON_LATENCY_MS", "5000"))
        )


class ConfigManager:
    """Manages application configuration."""
    
    def __init__(self):
        self.agent_config = AgentConfig.from_env()
        self.monitoring_config = MonitoringConfig.from_env()
    
    def get_agent_config(self) -> AgentConfig:
        """Get agent configuration."""
        return self.agent_config
    
    def get_monitoring_config(self) -> MonitoringConfig:
        """Get monitoring configuration."""
        return self.monitoring_config
    
    def log_config(self):
        """Log configuration for debugging."""
        print("\n" + "="*60)
        print("Configuration")
        print("="*60)
        print(f"Agent Name: {self.agent_config.name}")
        print(f"Model: {self.agent_config.model_provider}/{self.agent_config.model_name}")
        print(f"Rate Limit: {self.agent_config.requests_per_second} req/s")
        print(f"Max Context: {self.agent_config.max_context_tokens} tokens")
        print(f"Max Retries: {self.agent_config.max_retries}")
        print(f"Log Level: {self.agent_config.log_level.value}")
        print("="*60)


# Global config manager instance
_config_manager: Optional[ConfigManager] = None


def get_config() -> ConfigManager:
    """Get global config manager."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def reset_config():
    """Reset global config manager (for testing)."""
    global _config_manager
    _config_manager = None