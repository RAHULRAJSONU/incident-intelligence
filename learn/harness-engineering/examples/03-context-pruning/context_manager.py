"""
Context Manager for Agent Conversations

This module implements dynamic context management with pruning and summarization.
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import time


class PruningStrategy(Enum):
    """Context pruning strategies."""
    FIFO = "fifo"              # First-in-first-out (remove oldest)
    RELEVANCE = "relevance"    # Remove least relevant messages
    TOKEN_BASED = "token_based"  # Remove until under token budget


@dataclass
class Message:
    """Represents a conversation message."""
    role: str  # "user", "assistant", "tool"
    content: str
    timestamp: float = field(default_factory=time.time)
    token_count: int = 0
    relevance_score: float = 1.0
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        if self.token_count == 0:
            # Simple token estimation: ~4 chars per token
            self.token_count = len(self.content) // 4


@dataclass
class ContextWindow:
    """Manages a window of conversation messages."""
    max_tokens: int = 4000
    messages: List[Message] = field(default_factory=list)
    summary: Optional[str] = None
    summary_tokens: int = 0
    
    def total_tokens(self) -> int:
        """Calculate total tokens in context."""
        total = sum(m.token_count for m in self.messages)
        if self.summary:
            total += self.summary_tokens
        return total
    
    def add_message(self, message: Message):
        """Add a message to the context."""
        self.messages.append(message)
        self._enforce_budget()
    
    def _enforce_budget(self):
        """Enforce token budget."""
        while self.total_tokens() > self.max_tokens and len(self.messages) > 1:
            self._prune_one_message()
    
    def _prune_one_message(self):
        """Prune one message using relevance-based strategy."""
        if len(self.messages) <= 2:
            # Keep at least 2 messages for context
            return
        
        # Score each message for pruning
        scores = []
        for i, msg in enumerate(self.messages):
            # Lower score = better candidate for pruning
            score = self._calculate_prune_score(msg, i)
            scores.append((score, i))
        
        # Remove lowest scored message
        _, idx_to_remove = min(scores, key=lambda x: x[0])
        removed = self.messages.pop(idx_to_remove)
        print(f"Pruned message: {removed.role[:10]}... ({removed.token_count} tokens)")
    
    def _calculate_prune_score(self, msg: Message, index: int) -> float:
        """Calculate score for pruning (lower = better to prune)."""
        score = 0.0
        
        # Recency bonus (older = higher chance of pruning)
        age = time.time() - msg.timestamp
        score += age / 3600  # Hours since message
        
        # Role penalties (tools are good candidates for pruning)
        if msg.role == "tool":
            score += 5.0
        elif msg.role == "system":
            score += 2.0
        
        # Relevance penalty (lower relevance = higher chance of pruning)
        score -= msg.relevance_score * 10
        
        # Position bonus (middle messages might be more important)
        if index < 2 or index > len(self.messages) - 3:
            score += 1.0
        
        return score
    
    def create_summary(self) -> str:
        """Create a summary of older messages."""
        if len(self.messages) < 5:
            return ""
        
        # Take first 3 messages to summarize
        messages_to_summarize = self.messages[:3]
        self.messages = self.messages[3:]
        
        # Simple summary (in production, use an LLM)
        summary_parts = []
        for msg in messages_to_summarize:
            summary_parts.append(f"[{msg.role}]: {msg.content[:100]}...")
        
        self.summary = "Previous conversation:\n" + "\n".join(summary_parts)
        self.summary_tokens = len(self.summary) // 4
        
        return self.summary
    
    def get_context(self) -> List[Dict]:
        """Get context for model input."""
        context = []
        
        if self.summary:
            context.append({
                "role": "system",
                "content": self.summary
            })
        
        for msg in self.messages:
            context.append({
                "role": msg.role,
                "content": msg.content
            })
        
        return context


class ContextManager:
    """Manages context for an agent conversation."""
    
    def __init__(
        self,
        max_tokens: int = 4000,
        summary_threshold: int = 3500,
        pruning_strategy: PruningStrategy = PruningStrategy.RELEVANCE
    ):
        self.max_tokens = max_tokens
        self.summary_threshold = summary_threshold
        self.pruning_strategy = pruning_strategy
        self.window = ContextWindow(max_tokens=max_tokens)
    
    def add_user_message(self, content: str, relevance_score: float = 1.0) -> Message:
        """Add a user message."""
        message = Message(
            role="user",
            content=content,
            relevance_score=relevance_score
        )
        self.window.add_message(message)
        return message
    
    def add_assistant_message(self, content: str) -> Message:
        """Add an assistant message."""
        message = Message(
            role="assistant",
            content=content
        )
        self.window.add_message(message)
        return message
    
    def add_tool_message(self, content: str, tool_name: str = "tool") -> Message:
        """Add a tool message."""
        message = Message(
            role="tool",
            content=f"[Tool: {tool_name}] {content}",
            relevance_score=0.8
        )
        self.window.add_message(message)
        return message
    
    def check_and_summarize(self) -> Optional[str]:
        """Check if summarization is needed, return summary if created."""
        if self.window.total_tokens() > self.summary_threshold:
            return self.window.create_summary()
        return None
    
    def get_context(self) -> List[Dict]:
        """Get current context."""
        return self.window.get_context()
    
    def get_token_count(self) -> int:
        """Get current token count."""
        return self.window.total_tokens()
    
    def reset(self):
        """Reset the context manager."""
        self.window = ContextWindow(max_tokens=self.max_tokens)


def main():
    """Run context manager examples."""
    print("="*60)
    print("Context Pruning & Summarization")
    print("="*60)
    
    # Example 1: Basic context management
    print("\n--- Example 1: Basic context management ---")
    
    manager = ContextManager(max_tokens=500, summary_threshold=450)
    
    # Add messages
    for i in range(10):
        content = f"This is message number {i}. It contains some text to simulate a real message that would be part of a conversation between a user and an AI agent."
        manager.add_user_message(content)
        print(f"Added message {i}. Tokens: {manager.get_token_count()}")
    
    # Check if summary needed
    summary = manager.check_and_summarize()
    if summary:
        print(f"\nSummary created: {summary[:100]}...")
        print(f"Total tokens after summary: {manager.get_token_count()}")
    
    # Example 2: Relevance-based pruning
    print("\n--- Example 2: Relevance-based pruning ---")
    
    manager2 = ContextManager(max_tokens=300, summary_threshold=250)
    
    # Add high-relevance messages
    manager2.add_user_message("User question: What is AI?", relevance_score=1.0)
    manager2.add_assistant_message("AI is computer science focused on creating intelligent agents.")
    
    # Add low-relevance messages (should be pruned first)
    for i in range(5):
        manager2.add_user_message(f"Old message {i} with low relevance", relevance_score=0.2)
        print(f"Added message. Tokens: {manager2.get_token_count()}")
    
    # Add another high-relevance message
    manager2.add_user_message("New important question: How does it work?", relevance_score=0.9)
    print(f"\nFinal tokens: {manager2.get_token_count()}")
    
    # Example 3: Context window for model input
    print("\n--- Example 3: Context window for model input ---")
    
    manager3 = ContextManager(max_tokens=400)
    
    manager3.add_user_message("User: What is Python?")
    manager3.add_assistant_message("Assistant: Python is a programming language.")
    manager3.add_tool_message("Tool result: Python was created in 1991 by Guido van Rossum.")
    manager3.add_user_message("User: What are its key features?")
    
    context = manager3.get_context()
    print(f"Context contains {len(context)} messages:")
    for msg in context:
        print(f"  - {msg['role']}: {msg['content'][:50]}...")


if __name__ == "__main__":
    main()