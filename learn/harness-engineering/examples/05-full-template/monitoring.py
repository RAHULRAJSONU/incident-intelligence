"""
Monitoring and Observability for Production Agent

This module provides monitoring, logging, and observability for the agent.
"""

import time
import json
import logging
import uuid
from typing import Dict, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class LogType(Enum):
    """Types of log entries."""
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    DEBUG = "DEBUG"
    METRIC = "METRIC"
    TRACE = "TRACE"


class AgentLogLevel(Enum):
    """Agent log levels (for config compatibility)."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class LogEntry:
    """A log entry."""
    timestamp: float = field(default_factory=time.time)
    log_type: LogType = LogType.INFO
    message: str = ""
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent_id: str = ""
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "timestamp": datetime.fromtimestamp(self.timestamp).isoformat(),
            "type": self.log_type.value,
            "message": self.message,
            "trace_id": self.trace_id,
            "agent_id": self.agent_id,
            "metadata": self.metadata
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict())


class Logger:
    """Structured logger for the agent."""
    
    def __init__(self, agent_id: str, log_level: str = LogType.INFO.value):
        """Initialize logger."""
        self.agent_id = agent_id
        self.log_level_str = log_level if isinstance(log_level, str) else log_level.value
        self.history: List[LogEntry] = []
    
    def _should_log(self, log_type: LogType) -> bool:
        """Check if log should be written."""
        order = {
            LogType.DEBUG.value: 0,
            LogType.INFO.value: 1,
            LogType.WARNING.value: 2,
            LogType.ERROR.value: 3
        }
        return order[log_type.value] >= order[self.log_level_str]
    
    def log(self, log_type: LogType, message: str, metadata: Optional[Dict] = None):
        """Create a log entry."""
        if not self._should_log(log_type):
            return
        
        entry = LogEntry(
            log_type=log_type,
            message=message,
            agent_id=self.agent_id,
            metadata=metadata or {}
        )
        
        self.history.append(entry)
        print(entry.to_json())
    
    def info(self, message: str, metadata: Optional[Dict] = None):
        """Log info message."""
        self.log(LogType.INFO, message, metadata)
    
    def warning(self, message: str, metadata: Optional[Dict] = None):
        """Log warning message."""
        self.log(LogType.WARNING, message, metadata)
    
    def error(self, message: str, metadata: Optional[Dict] = None):
        """Log error message."""
        self.log(LogType.ERROR, message, metadata)
    
    def debug(self, message: str, metadata: Optional[Dict] = None):
        """Log debug message."""
        self.log(LogType.DEBUG, message, metadata)
    
    def trace(self, trace_id: str, message: str):
        """Log trace message."""
        self.log(LogType.TRACE, message, {"trace_id": trace_id})


class Metrics:
    """Metrics collection for the agent."""
    
    def __init__(self, agent_id: str):
        """Initialize metrics."""
        self.agent_id = agent_id
        self.counters: Dict[str, int] = {}
        self.histograms: Dict[str, List[float]] = {}
        self.start_time = time.time()
    
    def increment(self, name: str, value: int = 1):
        """Increment a counter."""
        self.counters[name] = self.counters.get(name, 0) + value
    
    def record(self, name: str, value: float):
        """Record a value for histogram."""
        if name not in self.histograms:
            self.histograms[name] = []
        self.histograms[name].append(value)
    
    def get_summary(self) -> Dict:
        """Get metrics summary."""
        summary = {
            "agent_id": self.agent_id,
            "uptime_seconds": time.time() - self.start_time,
            "counters": self.counters.copy(),
            "histograms": {}
        }
        
        for name, values in self.histograms.items():
            if values:
                summary["histograms"][name] = {
                    "count": len(values),
                    "min": min(values),
                    "max": max(values),
                    "avg": sum(values) / len(values)
                }
        
        return summary


class Tracer:
    """Distributed tracing for agent operations."""
    
    def __init__(self, agent_id: str):
        """Initialize tracer."""
        self.agent_id = agent_id
        self.current_trace: Optional[Dict] = None
        self.spans: List[Dict] = []
    
    def start_trace(self, operation: str) -> str:
        """Start a new trace."""
        trace_id = str(uuid.uuid4())[:8]
        self.current_trace = {
            "trace_id": trace_id,
            "operation": operation,
            "start_time": time.time(),
            "agent_id": self.agent_id,
            "spans": []
        }
        return trace_id
    
    def start_span(self, name: str, trace_id: str) -> Dict:
        """Start a new span."""
        span = {
            "name": name,
            "trace_id": trace_id,
            "start_time": time.time(),
            "agent_id": self.agent_id
        }
        
        if self.current_trace:
            self.current_trace["spans"].append(span)
        
        return span
    
    def end_span(self, span: Dict, success: bool = True, error: Optional[str] = None):
        """End a span."""
        span["end_time"] = time.time()
        span["success"] = success
        if error:
            span["error"] = error
        
        if self.current_trace:
            span["duration_ms"] = (span["end_time"] - span["start_time"]) * 1000
    
    def get_trace(self, trace_id: str) -> Optional[Dict]:
        """Get a trace by ID."""
        if self.current_trace and self.current_trace["trace_id"] == trace_id:
            return self.current_trace
        return None


class Monitoring:
    """Unified monitoring for the agent."""
    
    def __init__(self, agent_id: str, log_level: LogType = LogType.INFO):
        """Initialize monitoring."""
        self.logger = Logger(agent_id, log_level)
        self.metrics = Metrics(agent_id)
        self.tracer = Tracer(agent_id)
    
    def log_request(self, request_id: str, request_type: str, duration_ms: float, success: bool):
        """Log a request."""
        self.metrics.increment(f"requests.{request_type}")
        self.metrics.increment("requests.total")
        self.metrics.record("request_duration", duration_ms)
        
        if success:
            self.metrics.increment("requests.success")
        else:
            self.metrics.increment("requests.failed")
        
        self.logger.info(
            f"Request completed",
            {
                "request_id": request_id,
                "request_type": request_type,
                "duration_ms": duration_ms,
                "success": success
            }
        )
    
    def log_error(self, error_type: str, error_message: str, trace_id: str):
        """Log an error."""
        self.metrics.increment(f"errors.{error_type}")
        
        self.logger.error(
            f"Error occurred",
            {
                "error_type": error_type,
                "error_message": error_message,
                "trace_id": trace_id
            }
        )
    
    def get_status(self) -> Dict:
        """Get monitoring status."""
        return {
            "metrics": self.metrics.get_summary(),
            "logger_level": self.logger.level.value,
            "logger_history_length": len(self.logger.history)
        }


def main():
    """Run monitoring examples."""
    print("="*60)
    print("Monitoring and Observability")
    print("="*60)
    
    # Example 1: Logger
    print("\n--- Example 1: Logger ---")
    logger = Logger(agent_id="test_agent", level=LogType.INFO)
    
    logger.info("Starting agent")
    logger.warning("High memory usage detected")
    logger.error("Connection failed")
    
    # Example 2: Metrics
    print("\n--- Example 2: Metrics ---")
    metrics = Metrics(agent_id="test_agent")
    
    # Simulate some requests
    for i in range(5):
        metrics.increment("requests.processed")
        metrics.record("request_duration", 10 + i * 2)
    
    # Simulate an error
    metrics.increment("errors.connection")
    
    summary = metrics.get_summary()
    print(f"Metrics summary:")
    print(f"  Requests processed: {summary['counters'].get('requests.processed', 0)}")
    print(f"  Request duration min: {summary['histograms'].get('request_duration', {}).get('min', 0):.1f}ms")
    print(f"  Request duration max: {summary['histograms'].get('request_duration', {}).get('max', 0):.1f}ms")
    
    # Example 3: Tracer
    print("\n--- Example 3: Tracer ---")
    tracer = Tracer(agent_id="test_agent")
    
    trace_id = tracer.start_trace("user_query")
    print(f"Started trace: {trace_id}")
    
    span1 = tracer.start_span("parse_query", trace_id)
    time.sleep(0.01)
    tracer.end_span(span1)
    
    span2 = tracer.start_span("process_query", trace_id)
    time.sleep(0.02)
    tracer.end_span(span2)
    
    trace = tracer.get_trace(trace_id)
    print(f"Trace spans: {len(trace['spans']) if trace else 0}")
    
    # Example 4: Unified Monitoring
    print("\n--- Example 4: Unified Monitoring ---")
    monitoring = Monitoring(agent_id="production_agent", log_level=LogType.DEBUG)
    
    trace_id = monitoring.tracer.start_trace("agent_run")
    monitoring.logger.info(f"Starting agent run", {"trace_id": trace_id})
    
    # Simulate work
    time.sleep(0.01)
    
    monitoring.log_request(
        request_id="req_123",
        request_type="conversation",
        duration_ms=15.3,
        success=True
    )
    
    status = monitoring.get_status()
    print(f"Monitoring status:")
    print(f"  Logger history: {status['logger_history_length']} entries")
    print(f"  Metrics counters: {list(status['metrics']['counters'].keys())}")


if __name__ == "__main__":
    main()