"""
Conversation Summarizer

This module implements conversation summarization for agent contexts.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from context_manager import Message


@dataclass
class SummaryConfig:
    """Configuration for summarization."""
    max_summary_length: int = 200
    max_messages_to_summarize: int = 3
    include_tool_results: bool = True
    preserve_latest: int = 2


class SimpleSummarizer:
    """Simple rule-based summarizer (for demo purposes)."""
    
    def __init__(self, config: Optional[SummaryConfig] = None):
        self.config = config or SummaryConfig()
    
    def summarize_messages(self, messages: List[Message]) -> str:
        """
        Summarize a list of messages.
        
        Args:
            messages: List of messages to summarize
        
        Returns:
            Summary string
        """
        if not messages:
            return ""
        
        # Take recent messages
        recent = messages[-self.config.max_messages_to_summarize:]
        
        # Build summary
        summary_parts = []
        
        for msg in recent:
            # Skip very short messages
            if len(msg.content) < 20:
                continue
            
            # Format based on role
            if msg.role == "user":
                summary_parts.append(f"User asked: {msg.content[:100]}")
            elif msg.role == "assistant":
                summary_parts.append(f"Assistant responded: {msg.content[:100]}")
            elif msg.role == "tool" and self.config.include_tool_results:
                summary_parts.append(f"Tool result: {msg.content[:80]}")
        
        if not summary_parts:
            return "Conversation summary (no significant content)."
        
        return f"Previous conversation:\n" + "\n".join(summary_parts)


class LLMBasedSummarizer:
    """Mock LLM-based summarizer (would use an LLM in production)."""
    
    def __init__(self, config: Optional[SummaryConfig] = None):
        self.config = config or SummaryConfig()
    
    def summarize_messages(self, messages: List[Message]) -> str:
        """
        Summarize using LLM (mock implementation).
        
        In production, this would call an LLM with:
        1. Instruction prompt
        2. Messages to summarize
        3. Output format specification
        """
        if not messages:
            return ""
        
        # Extract content
        text = "\n".join([f"[{m.role}]: {m.content}" for m in messages])
        
        # In production, this would call an LLM:
        # prompt = f"""Summarize the following conversation in under {self.config.max_summary_length} words:
        # {text}
        # Summary:"""
        # summary = llm.generate(prompt)
        
        # Mock summary for demo
        summary = f"Conversation summary (would use LLM in production). {len(messages)} messages summarized. Length: {len(text)} chars."
        
        return summary[:self.config.max_summary_length]


def create_summarizer(use_llm: bool = False, config: Optional[SummaryConfig] = None):
    """Factory function to create a summarizer."""
    if use_llm:
        return LLMBasedSummarizer(config)
    return SimpleSummarizer(config)


def main():
    """Run summarizer examples."""
    print("="*60)
    print("Conversation Summarizer")
    print("="*60)
    
    # Create test messages
    messages = [
        Message(role="user", content="What is machine learning?", token_count=5),
        Message(role="assistant", content="Machine learning is a subset of AI that enables systems to learn from data.", token_count=12),
        Message(role="user", content="Can you explain neural networks?", token_count=5),
        Message(role="assistant", content="Neural networks are computing systems inspired by biological neural networks.", token_count=14),
        Message(role="tool", content="[Tool: search] Neural networks use layers of nodes to process information.", token_count=10),
        Message(role="user", content="What are the applications?", token_count=4),
        Message(role="assistant", content="Applications include image recognition, natural language processing, and game playing.", token_count=15),
    ]
    
    # Example 1: Simple summarizer
    print("\n--- Example 1: Simple summarizer ---")
    summarizer = SimpleSummarizer()
    summary = summarizer.summarize_messages(messages)
    print(f"Summary:\n{summary}")
    
    # Example 2: LLM-based summarizer (mock)
    print("\n--- Example 2: LLM-based summarizer (mock) ---")
    llm_summarizer = LLMBasedSummarizer()
    summary = llm_summarizer.summarize_messages(messages)
    print(f"Summary:\n{summary}")
    
    # Example 3: Token-efficient summarization
    print("\n--- Example 3: Token-efficient summarization ---")
    
    original_tokens = sum(m.token_count for m in messages)
    print(f"Original messages: {len(messages)} messages, ~{original_tokens} tokens")
    
    # Summarize first 3 messages
    to_summarize = messages[:3]
    remaining = messages[3:]
    
    summary = SimpleSummarizer().summarize_messages(to_summarize)
    summary_tokens = len(summary) // 4
    
    print(f"Summary: ~{summary_tokens} tokens")
    print(f"Remaining: {len(remaining)} messages")
    print(f"Token savings: {original_tokens - summary_tokens} tokens")


if __name__ == "__main__":
    main()