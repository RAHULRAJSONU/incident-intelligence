"""
Agent with Context Management

This example demonstrates how to integrate context management into an agent system.
"""

import time
from typing import List, Dict, Optional
from dataclasses import dataclass
from context_manager import ContextManager, Message, PruningStrategy
from summarizer import SimpleSummarizer, create_summarizer


@dataclass
class AgentConfig:
    """Configuration for the agent."""
    max_context_tokens: int = 4000
    summary_threshold: int = 3500
    pruning_strategy: PruningStrategy = PruningStrategy.RELEVANCE
    use_summarization: bool = True


class AgentWithContext:
    """An agent with built-in context management."""
    
    def __init__(self, name: str, config: Optional[AgentConfig] = None):
        self.name = name
        self.config = config or AgentConfig()
        self.context_manager = ContextManager(
            max_tokens=self.config.max_context_tokens,
            summary_threshold=self.config.summary_threshold,
            pruning_strategy=self.config.pruning_strategy
        )
        self.summarizer = SimpleSummarizer()
        self.conversation_history: List[Dict] = []
    
    def send_message(self, user_message: str) -> str:
        """
        Send a user message and get assistant response.
        
        Args:
            user_message: Message from the user
        
        Returns:
            Assistant response
        """
        print(f"\n{'='*60}")
        print(f"User: {user_message}")
        print(f"Context tokens: {self.context_manager.get_token_count()}")
        
        # Add user message
        self.context_manager.add_user_message(user_message)
        
        # Check if summarization needed
        if self.config.use_summarization:
            summary = self.context_manager.check_and_summarize()
            if summary:
                print(f"Created summary: {summary[:80]}...")
        
        # Get context for "model" (in production, this would call LLM)
        context = self.context_manager.get_context()
        
        # Simulate model response
        response = self._generate_response(context)
        
        # Add assistant message
        self.context_manager.add_assistant_message(response)
        
        # Track in history
        self.conversation_history.append({
            "user": user_message,
            "assistant": response
        })
        
        print(f"Assistant: {response[:100]}...")
        print(f"New context tokens: {self.context_manager.get_token_count()}")
        
        return response
    
    def _generate_response(self, context: List[Dict]) -> str:
        """Simulate generating a response from context."""
        if not context:
            return "I'm ready to help!"
        
        # In production, this would call an LLM
        # For demo, we generate a simple response based on context
        last_user_message = context[-1]["content"] if context else ""
        
        responses = [
            "I understand. Let me help you with that.",
            "That's an interesting question. Here's what I found.",
            "Based on our conversation, I can help you with that.",
            "I can assist you with that request.",
        ]
        
        return responses[hash(last_user_message) % len(responses)]
    
    def get_stats(self) -> Dict:
        """Get agent statistics."""
        return {
            "name": self.name,
            "total_conversations": len(self.conversation_history),
            "current_tokens": self.context_manager.get_token_count(),
            "history": self.conversation_history
        }
    
    def reset(self):
        """Reset the agent's context."""
        self.context_manager.reset()
        self.conversation_history = []
        print(f"\nReset {self.name}'s context")


def main():
    """Run agent with context examples."""
    print("="*60)
    print("Agent with Context Management")
    print("="*60)
    
    # Example 1: Normal conversation
    print("\n--- Example 1: Normal conversation ---")
    
    agent = AgentWithContext(
        name="ResearchAssistant",
        config=AgentConfig(
            max_context_tokens=800,
            summary_threshold=700
        )
    )
    
    # Simulate a multi-turn conversation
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
    
    for message in messages:
        agent.send_message(message)
    
    stats = agent.get_stats()
    print(f"\nFinal stats:")
    print(f"  Total conversations: {stats['total_conversations']}")
    print(f"  Final tokens: {stats['current_tokens']}")
    
    # Example 2: Long conversation with summarization
    print("\n--- Example 2: Long conversation ---")
    
    agent2 = AgentWithContext(
        name="HelpDeskAgent",
        config=AgentConfig(
            max_context_tokens=600,
            summary_threshold=500,
            use_summarization=True
        )
    )
    
    # Simulate long conversation
    questions = [f"Question {i}: What is topic {i}?" for i in range(15)]
    
    for question in questions:
        agent2.send_message(question)
    
    # Check if summary was created
    summary = agent2.context_manager.check_and_summarize()
    if summary:
        print(f"\nSummary from long conversation: {summary[:100]}...")
    
    print(f"\nFinal tokens: {agent2.context_manager.get_token_count()}")
    
    # Example 3: Context reset
    print("\n--- Example 3: Context reset ---")
    
    agent2.reset()
    print(f"After reset, tokens: {agent2.context_manager.get_token_count()}")


if __name__ == "__main__":
    main()