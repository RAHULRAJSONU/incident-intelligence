"""
Agent with Rate Limiting

This example demonstrates integrating rate limiting into an agent system.
"""

import time
from typing import Dict, Optional, List
from dataclasses import dataclass
from rate_limiter import (
    RateLimiter, RateLimitConfig, RateLimitStrategy,
    AdaptiveRateLimiter, GlobalRateLimiter
)


@dataclass
class AgentConfig:
    """Configuration for the agent."""
    requests_per_second: float = 10.0
    burst_size: int = 20
    strategy: RateLimitStrategy = RateLimitStrategy.TOKEN_BUCKET
    use_adaptive: bool = True


class RateLimitedAgent:
    """An agent with rate limiting."""
    
    def __init__(self, name: str, config: Optional[AgentConfig] = None):
        self.name = name
        self.config = config or AgentConfig()
        
        # Initialize rate limiter
        rate_config = RateLimitConfig(
            requests_per_second=self.config.requests_per_second,
            burst_size=self.config.burst_size,
            strategy=self.config.strategy
        )
        self.rate_limiter = RateLimiter(rate_config)
        
        # Adaptive rate limiter (optional)
        self.adaptive_limiter = AdaptiveRateLimiter() if self.config.use_adaptive else None
        
        # Stats
        self.request_count = 0
        self.rate_limited_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.total_wait_time = 0.0
    
    def make_request(self, request_type: str, data: Dict) -> Dict:
        """
        Make a request through the rate limiter.
        
        Args:
            request_type: Type of request
            data: Request data
        
        Returns:
            Response from the request
        """
        self.request_count += 1
        
        # Check rate limit
        if not self.rate_limiter.acquire():
            self.rate_limited_count += 1
            wait_time = self.rate_limiter.get_wait_time()
            self.total_wait_time += wait_time
            
            print(f"  Rate limited! Waiting {wait_time:.3f}s...")
            time.sleep(wait_time)
        
        # Simulate request processing
        time.sleep(0.05)  # Simulate work
        
        # Simulate success/failure
        import random
        is_success = random.random() > 0.2
        
        if is_success:
            self.success_count += 1
            if self.adaptive_limiter:
                self.adaptive_limiter.record_success()
        else:
            self.failure_count += 1
            if self.adaptive_limiter:
                self.adaptive_limiter.record_failure()
        
        return {
            "type": request_type,
            "data": data,
            "success": is_success,
            "request_number": self.request_count
        }
    
    def run_conversation(self, messages: List[str]) -> List[Dict]:
        """Run a conversation with rate limiting."""
        print(f"\n{'='*60}")
        print(f"Agent '{self.name}' running conversation")
        print(f"{'='*60}")
        
        responses = []
        
        for i, message in enumerate(messages):
            print(f"\nMessage {i+1}/{len(messages)}: {message[:40]}...")
            
            response = self.make_request(
                request_type="conversation",
                data={"message": message}
            )
            
            responses.append(response)
            
            if self.adaptive_limiter:
                rate = self.adaptive_limiter.get_rate()
                print(f"  Adaptive rate: {rate:.2f} req/s")
        
        return responses
    
    def get_stats(self) -> Dict:
        """Get agent statistics."""
        stats = {
            "name": self.name,
            "total_requests": self.request_count,
            "rate_limited": self.rate_limited_count,
            "success": self.success_count,
            "failure": self.failure_count,
            "total_wait_time": self.total_wait_time,
            "success_rate": self.success_count / self.request_count if self.request_count > 0 else 0,
            "rate_limited_rate": self.rate_limited_count / self.request_count if self.request_count > 0 else 0
        }
        
        if self.adaptive_limiter:
            stats["current_rate"] = self.adaptive_limiter.get_rate()
            stats["failure_rate"] = self.adaptive_limiter.get_failure_rate()
        
        return stats


def main():
    """Run agent with rate limiting examples."""
    print("="*60)
    print("Agent with Rate Limiting")
    print("="*60)
    
    # Example 1: Normal conversation with rate limiting
    print("\n--- Example 1: Normal conversation ---")
    
    agent = RateLimitedAgent(
        name="RateLimitedAssistant",
        config=AgentConfig(
            requests_per_second=5.0,
            burst_size=10,
            use_adaptive=True
        )
    )
    
    messages = [
        "What is artificial intelligence?",
        "Can you explain machine learning?",
        "How are neural networks used?",
        "What are the applications of AI?",
        "Tell me about natural language processing.",
        "What is computer vision?",
        "How does reinforcement learning work?",
        "What are the ethical considerations?",
    ]
    
    responses = agent.run_conversation(messages)
    
    print(f"\n{'='*60}")
    print("Statistics:")
    print(f"{'='*60}")
    
    stats = agent.get_stats()
    print(f"  Total requests: {stats['total_requests']}")
    print(f"  Success: {stats['success']} ({stats['success_rate']*100:.1f}%)")
    print(f"  Rate limited: {stats['rate_limited']} ({stats['rate_limited_rate']*100:.1f}%)")
    print(f"  Total wait time: {stats['total_wait_time']:.3f}s")
    
    if agent.adaptive_limiter:
        print(f"  Current rate: {stats['current_rate']:.2f} req/s")
        print(f"  Failure rate: {stats['failure_rate']*100:.1f}%")
    
    # Example 2: Bursty workload
    print("\n--- Example 2: Bursty workload ---")
    
    agent2 = RateLimitedAgent(
        name="BurstyAgent",
        config=AgentConfig(
            requests_per_second=2.0,
            burst_size=5,
            use_adaptive=True
        )
    )
    
    # Simulate burst of requests
    print("Simulating burst of 15 requests:")
    for i in range(15):
        response = agent2.make_request(
            request_type="burst",
            data={"batch": 1, "index": i}
        )
        status = "✓" if response["success"] else "✗"
        print(f"  [{status}] Request {i+1}")
    
    print(f"\nBurst statistics:")
    burst_stats = agent2.get_stats()
    print(f"  Rate limited: {burst_stats['rate_limited']}")
    print(f"  Total wait time: {burst_stats['total_wait_time']:.3f}s")


if __name__ == "__main__":
    main()