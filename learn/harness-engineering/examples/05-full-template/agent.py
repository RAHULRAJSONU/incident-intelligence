"""
Production Agent Implementation

This module implements a production-ready agent with all reliability patterns.
"""

import time
import random
from typing import Dict, List, Optional
from dataclasses import dataclass

from monitoring import Monitoring, LogType, Logger, AgentLogLevel
from context_manager import ContextManager
from rate_limiter import RateLimiter, RateLimitConfig, RateLimitStrategy
from circuit_breaker import CircuitBreaker


class AgentTool:
    """Represents a tool available to the agent."""
    
    def __init__(self, name: str, description: str, func):
        self.name = name
        self.description = description
        self.func = func
        self.execution_count = 0
        self.failure_count = 0
    
    def execute(self, input_data: Dict) -> Dict:
        self.execution_count += 1
        start_time = time.time()
        
        try:
            result = self.func(input_data)
            return {
                "success": True,
                "result": result,
                "tool": self.name,
                "duration_ms": (time.time() - start_time) * 1000
            }
        except Exception as e:
            self.failure_count += 1
            return {
                "success": False,
                "error": str(e),
                "tool": self.name,
                "duration_ms": (time.time() - start_time) * 1000
            }


class ProductionAgent:
    """A production-ready agent with all reliability patterns."""
    
    def __init__(self, name: str):
        self.name = name
        
        # Monitoring
        self.logger = Logger(name, "INFO")
        self.monitoring = Monitoring(agent_id=name, log_level="INFO")
        
        # Context management
        self.context_manager = ContextManager(max_tokens=4000, summary_threshold=3500)
        
        # Rate limiting
        rate_config = RateLimitConfig(
            requests_per_second=10.0,
            burst_size=20,
            strategy=RateLimitStrategy.TOKEN_BUCKET
        )
        self.rate_limiter = RateLimiter(rate_config)
        
        # Circuit breaker
        self.tool_circuit_breaker = CircuitBreaker(
            name=f"{name}_tools",
            failure_threshold=5,
            recovery_timeout=30.0
        )
        
        # Tools
        self.tools: Dict[str, AgentTool] = {}
        
        # Statistics
        self.total_requests = 0
        self.total_success = 0
        self.total_failures = 0
        
        self.logger.info("Agent initialized")
    
    def register_tool(self, name: str, func, description: str):
        tool = AgentTool(name=name, description=description, func=func)
        self.tools[name] = tool
        self.logger.info(f"Registered tool: {name}")
    
    def _check_rate_limit(self) -> bool:
        return self.rate_limiter.acquire()
    
    def execute_tool(self, tool_name: str, input_data: Dict) -> Dict:
        tool = self.tools.get(tool_name)
        if not tool:
            error = f"Tool '{tool_name}' not found"
            self.monitoring.log_error("tool_not_found", error, "n/a")
            return {"success": False, "error": error}
        
        try:
            result = self.tool_circuit_breaker.call(tool.execute, input_data)
            
            if result["success"]:
                self.total_success += 1
            else:
                self.total_failures += 1
            
            return result
        except Exception as e:
            self.monitoring.log_error("tool_execution", str(e), "n/a")
            return {"success": False, "error": str(e)}
    
    def process_request(self, user_message: str) -> str:
        request_id = str(id(user_message))[:8]
        start_time = time.time()
        
        self.logger.info(f"Processing request: {request_id}")
        
        try:
            if not self._check_rate_limit():
                return "Rate limited. Please try again later."
            
            self.context_manager.add_user_message(user_message)
            
            if self.context_manager.check_and_summarize():
                self.logger.info("Created context summary")
            
            time.sleep(0.01)
            response = self._generate_response()
            
            self.context_manager.add_assistant_message(response)
            
            duration_ms = (time.time() - start_time) * 1000
            self.monitoring.log_request(
                request_id=request_id,
                request_type="process_request",
                duration_ms=duration_ms,
                success=True
            )
            
            self.total_requests += 1
            self.total_success += 1
            
            return response
            
        except Exception as e:
            self.monitoring.log_error("request_processing", str(e), request_id)
            self.total_failures += 1
            return "Error processing request."
    
    def _generate_response(self) -> str:
        responses = [
            "I understand. Let me help you with that.",
            "Based on our conversation, I can assist you with that request.",
            "I can help you explore that topic further.",
        ]
        return random.choice(responses)
    
    def run_conversation(self, messages: List[str]) -> List[str]:
        self.logger.info(f"Starting conversation with {len(messages)} messages")
        responses = []
        
        for i, message in enumerate(messages):
            response = self.process_request(message)
            responses.append(response)
            self.logger.debug(f"Message {i+1} completed")
        
        return responses
    
    def get_stats(self) -> Dict:
        return {
            "name": self.name,
            "total_requests": self.total_requests,
            "total_success": self.total_success,
            "total_failures": self.total_failures,
            "success_rate": self.total_success / self.total_requests if self.total_requests > 0 else 0,
            "tools_registered": len(self.tools),
            "context_tokens": self.context_manager.get_token_count()
        }


def main():
    print("="*60)
    print("Production Agent")
    print("="*60)
    
    agent = ProductionAgent(name="ProductionAssistant")
    
    def search_func(input_data: Dict) -> Dict:
        return {"results": f"Search results for {input_data.get('query', '')}"}
    
    def calculator_func(input_data: Dict) -> Dict:
        try:
            result = eval(input_data.get("expression", "0")) if input_data.get("expression", "0").strip() else 0
            return {"result": result}
        except:
            return {"error": "Invalid expression"}
    
    agent.register_tool("search", search_func, "Search for information")
    agent.register_tool("calculator", calculator_func, "Perform calculations")
    
    # Simple request
    print("\n--- Simple request ---")
    response = agent.process_request("What is 25 + 17?")
    print(f"Response: {response}")
    
    # Tool execution
    print("\n--- Tool execution ---")
    tool_result = agent.execute_tool("calculator", {"expression": "100 / 4"})
    print(f"Tool result: {tool_result}")
    
    # Multi-turn conversation
    print("\n--- Multi-turn conversation ---")
    messages = ["What is Python?", "Why is it popular?", "What are its features?"]
    responses = agent.run_conversation(messages)
    
    for msg, resp in zip(messages, responses):
        print(f"User: {msg}")
        print(f"Agent: {resp}")
    
    # Stats
    print("\n" + "="*60)
    print("Statistics")
    print("="*60)
    
    stats = agent.get_stats()
    print(f"Name: {stats['name']}")
    print(f"Total Requests: {stats['total_requests']}")
    print(f"Success Rate: {stats['success_rate']*100:.1f}%")
    print(f"Context Tokens: {stats['context_tokens']}")
    print(f"Tools Registered: {stats['tools_registered']}")


if __name__ == "__main__":
    main()