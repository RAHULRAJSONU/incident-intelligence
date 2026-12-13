"""
Tests for Context Management

Run with: py -m pytest test_context.py -v
"""

import pytest
import time
from context_manager import (
    ContextManager, Message, ContextWindow, PruningStrategy
)


class TestMessage:
    """Tests for the Message class."""
    
    def test_message_token_estimation(self):
        """Verify token estimation works."""
        msg = Message(role="user", content="A" * 100)
        assert msg.token_count > 0
        assert msg.token_count < 100  # Should be ~25 (100/4)
    
    def test_message_default_timestamp(self):
        """Verify default timestamp is set."""
        msg = Message(role="user", content="test")
        assert msg.timestamp > 0
        assert time.time() - msg.timestamp < 1  # Should be very recent


class TestContextWindow:
    """Tests for the ContextWindow class."""
    
    def test_add_message_within_budget(self):
        """Verify message is added when within budget."""
        window = ContextWindow(max_tokens=1000)
        msg = Message(role="user", content="test message", token_count=10)
        window.add_message(msg)
        assert len(window.messages) == 1
    
    def test_prune_oldest_message(self):
        """Verify pruning removes oldest messages."""
        window = ContextWindow(max_tokens=50)
        
        # Add messages that exceed budget
        for i in range(5):
            msg = Message(role="user", content=f"message {i} " * 10, token_count=15)
            window.add_message(msg)
        
        # Should have pruned to fit budget
        assert window.total_tokens() <= 50
    
    def test_create_summary(self):
        """Verify summary creation works."""
        window = ContextWindow(max_tokens=1000)
        
        # Add messages
        for i in range(5):
            msg = Message(role="user", content=f"message {i}", token_count=10)
            window.add_message(msg)
        
        # Create summary
        summary = window.create_summary()
        assert summary is not None
        assert len(window.messages) < 5  # Some messages should be pruned


class TestContextManager:
    """Tests for the ContextManager class."""
    
    def test_add_user_message(self):
        """Verify user message is added."""
        manager = ContextManager(max_tokens=1000)
        manager.add_user_message("test message")
        
        assert len(manager.window.messages) == 1
        assert manager.window.messages[0].role == "user"
    
    def test_add_assistant_message(self):
        """Verify assistant message is added."""
        manager = ContextManager(max_tokens=1000)
        manager.add_assistant_message("test response")
        
        assert len(manager.window.messages) == 1
        assert manager.window.messages[0].role == "assistant"
    
    def test_check_and_summarize(self):
        """Verify summarization is triggered."""
        manager = ContextManager(
            max_tokens=1000,
            summary_threshold=200
        )
        
        # Add messages to exceed threshold
        for i in range(5):
            manager.add_user_message(f"message {i} " * 20)
        
        summary = manager.check_and_summarize()
        assert summary is not None
    
    def test_get_context_format(self):
        """Verify context format for model input."""
        manager = ContextManager(max_tokens=1000)
        manager.add_user_message("test")
        manager.add_assistant_message("response")
        
        context = manager.get_context()
        assert len(context) == 2
        assert all("role" in msg and "content" in msg for msg in context)
    
    def test_token_count_tracking(self):
        """Verify token count is accurate."""
        manager = ContextManager(max_tokens=1000)
        initial = manager.get_token_count()
        
        manager.add_user_message("test message with some content")
        after_first = manager.get_token_count()
        
        manager.add_user_message("another message")
        after_second = manager.get_token_count()
        
        assert after_first > initial
        assert after_second > after_first
    
    def test_reset(self):
        """Verify reset clears context."""
        manager = ContextManager(max_tokens=1000)
        manager.add_user_message("test")
        manager.add_assistant_message("response")
        
        manager.reset()
        assert manager.get_token_count() == 0
        assert len(manager.window.messages) == 0


class TestIntegration:
    """Integration tests for context management."""
    
    def test_long_conversation(self):
        """Test context management in a long conversation."""
        manager = ContextManager(
            max_tokens=300,
            summary_threshold=250
        )
        
        # Simulate 20 messages
        for i in range(20):
            manager.add_user_message(f"Question {i} about topic {i} with some additional content")
            manager.add_assistant_message(f"Answer {i} with detailed explanation for the previous question")
            
            # Check for summarization periodically
            if i % 5 == 0:
                summary = manager.check_and_summarize()
                if summary:
                    print(f"Summary created at step {i}")
        
        # Verify context is within budget
        assert manager.get_token_count() <= 300
    
    def test_relevance_based_pruning(self):
        """Test that low-relevance messages are pruned first."""
        manager = ContextManager(
            max_tokens=200,
            pruning_strategy=PruningStrategy.RELEVANCE
        )
        
        # Add high-relevance messages
        manager.add_user_message("Important question", relevance_score=1.0)
        manager.add_assistant_message("Important answer")
        
        # Add low-relevance messages (should be pruned first)
        for i in range(5):
            manager.add_user_message(f"Old low relevance message {i}", relevance_score=0.2)
        
        # Add another high-relevance message
        manager.add_user_message("Another important question", relevance_score=0.9)
        
        # Get context
        context = manager.get_context()
        
        # Verify high-relevance messages are preserved
        context_text = " ".join(msg["content"] for msg in context)
        assert "Important question" in context_text or "Important answer" in context_text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])