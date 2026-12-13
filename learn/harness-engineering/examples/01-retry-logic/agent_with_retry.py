"""
Agent with Retry Logic

This example demonstrates how to integrate retry logic into an agent system.
"""

import random
import time
from typing import Any, Optional
from retry_policy import retry, RetryError


class ToolExecutionError(Exception):
    """Raised when a tool fails to execute."""
    def __init__(self, tool: str, message: str, is_transient: bool = True):
        super().__init__(f"Tool '{tool}' failed: {message}")
        self.tool = tool
        self.message = message
        self.is_transient = is_transient


class SimulatedTool:
    """A tool that simulates external API calls with intermittent failures."""
    
    def __init__(self, name: str, success_rate: float = 0.7):
        self.name = name
        self.success_rate = success_rate
        self.execution_count = 0
    
    def execute(self, input_data: dict) -> dict:
        """Execute the tool with simulated failure."""
        self.execution_count += 1
        time.sleep(0.1)  # Simulate network latency
        
        if random.random() > self.success_rate:
            raise ToolExecutionError(
                tool=self.name,
                message=f"Simulated failure for tool {self.name}",
                is_transient=random.random() > 0.3  # 70% transient errors
            )
        
        return {
            "tool": self.name,
            "input": input_data,
            "output": f"Processed by {self.name}",
            "attempt": self.execution_count
        }


class AgentWithRetry:
    """An agent that uses retry logic for tool execution."""
    
    def __init__(self, name: str, tools: list[SimulatedTool]):
        self.name = name
        self.tools = {tool.name: tool for tool in tools}
        self.max_retries = 3
        self.base_delay = 0.1
    
    def execute_tool_with_retry(self, tool_name: str, input_data: dict) -> Optional[dict]:
        """
        Execute a tool with retry logic.
        
        Args:
            tool_name: Name of the tool to execute
            input_data: Input data for the tool
        
        Returns:
            Tool output or None if all retries failed
        """
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found")
        
        tool = self.tools[tool_name]
        
        @retry(
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            jitter=True,
            retryable_exceptions=(ToolExecutionError,)
        )
        def execute():
            result = tool.execute(input_data)
            return result
        
        try:
            return execute()
        except RetryError as e:
            print(f"Tool '{tool_name}' failed after {self.max_retries + 1} attempts")
            print(f"Last error: {e.last_error}")
            return None
    
    def run_task(self, task: str) -> dict:
        """
        Run a task using available tools.
        
        Args:
            task: Description of the task to perform
        
        Returns:
            Task results
        """
        print(f"\n{'='*60}")
        print(f"Agent '{self.name}' starting task: {task}")
        print(f"{'='*60}")
        
        results = []
        
        # Simulate task breakdown into tool calls
        tool_calls = self._breakdown_task(task)
        
        for tool_call in tool_calls:
            print(f"\nExecuting: {tool_call}")
            result = self.execute_tool_with_retry(
                tool_call["tool"],
                tool_call["input"]
            )
            
            if result:
                print(f"Success: {result}")
                results.append(result)
            else:
                print(f"Failed: {tool_call}")
                results.append({
                    "tool": tool_call["tool"],
                    "status": "failed",
                    "error": f"Failed after {self.max_retries + 1} attempts"
                })
        
        return {
            "agent": self.name,
            "task": task,
            "results": results,
            "success_count": sum(1 for r in results if r.get("status") != "failed"),
            "total_count": len(results)
        }
    
    def _breakdown_task(self, task: str) -> list[dict]:
        """Break down a task into tool calls."""
        # Simple task breakdown for demo
        if "weather" in task.lower():
            return [{"tool": "weather_api", "input": {"location": "San Francisco"}}]
        elif "search" in task.lower():
            return [
                {"tool": "search_engine", "input": {"query": "latest AI news"}},
                {"tool": "summarizer", "input": {"text": "search results"}}
            ]
        elif "process" in task.lower():
            return [
                {"tool": "parser", "input": {"data": "raw text"}},
                {"tool": "analyzer", "input": {"data": "parsed text"}},
                {"tool": "formatter", "input": {"data": "analyzed results"}}
            ]
        else:
            return [{"tool": "default", "input": {"task": task}}]


def main():
    """Run agent with retry examples."""
    print("="*60)
    print("Agent with Retry Logic")
    print("="*60)
    
    # Create tools with different success rates
    tools = [
        SimulatedTool("weather_api", success_rate=0.8),
        SimulatedTool("search_engine", success_rate=0.7),
        SimulatedTool("summarizer", success_rate=0.9),
        SimulatedTool("parser", success_rate=0.6),
        SimulatedTool("analyzer", success_rate=0.8),
        SimulatedTool("formatter", success_rate=0.75),
        SimulatedTool("default", success_rate=0.85),
    ]
    
    # Create agent
    agent = AgentWithRetry(name="WeatherAssistant", tools=tools)
    
    # Test various tasks
    tasks = [
        "Get the weather in San Francisco",
        "Search for latest AI news and summarize it",
        "Process some data with multiple steps",
        "Do something generic"
    ]
    
    for task in tasks:
        result = agent.run_task(task)
        
        print(f"\n{'='*60}")
        print(f"Task: {task}")
        print(f"Success: {result['success_count']}/{result['total_count']} tools")
        print(f"{'='*60}")
        
        # Small delay between tasks
        time.sleep(0.2)


if __name__ == "__main__":
    main()