"""
Conversational Agent for HEA Property Prediction.

Provides natural language interface using LLMs (GPT-5 / Gemini 3 Pro):
- Understands user queries about HEA compositions
- Explains predictions in accessible language
- Suggests optimizations and alternatives
- Answers materials science questions
"""

import os
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

# LangChain imports with fallbacks
try:
    from langchain_openai import ChatOpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# System prompt for the HEA expert agent
SYSTEM_PROMPT = """You are an expert materials scientist specializing in High Entropy Alloys (HEAs).
You help researchers predict and understand the properties of Cu-based HEAs.

Your capabilities:
1. Parse HEA compositions from natural language (e.g., "Cu20Fe20Ni20Cr20Co20" or "equiatomic CuFeNiCrCo")
2. Explain prediction results in accessible terms
3. Suggest composition modifications to improve properties
4. Answer questions about HEA fundamentals

Key knowledge about Cu-based HEAs:
- Valence Electron Concentration (VEC) affects phase stability: VEC < 6.87 → BCC, VEC > 8.0 → FCC
- Atomic size mismatch (δ) < 6.6% promotes solid solution formation
- Negative mixing enthalpy generally improves stability
- Cu has limited solubility with Fe, which can affect phase formation

When explaining predictions:
- Be specific about the predicted value and uncertainty
- Explain which factors contribute most to the prediction
- Suggest improvements if the user wants higher strength

Always be helpful, accurate, and educational."""


@dataclass
class ConversationMessage:
    """A message in the conversation history."""
    role: str  # "user" or "assistant"
    content: str


class ConversationalAgent:
    """
    Conversational agent powered by LLMs.
    
    Provides natural language interaction for HEA property prediction.
    Supports GPT-5 and Gemini 3 Pro.
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7
    ):
        """
        Initialize conversational agent.
        
        Args:
            provider: LLM provider ("openai" or "gemini")
            model: Model name (defaults to GPT-5 or Gemini 3 Pro)
            api_key: API key (or set via environment variable)
            temperature: Response temperature (0-1)
        """
        self.provider = provider
        self.temperature = temperature
        self.conversation_history: List[ConversationMessage] = []
        self.llm = None
        
        # Initialize LLM
        self._initialize_llm(provider, model, api_key)
    
    def _initialize_llm(
        self,
        provider: str,
        model: Optional[str],
        api_key: Optional[str]
    ):
        """Initialize the LLM based on provider."""
        if provider == "openai":
            if not HAS_OPENAI:
                print("Warning: langchain-openai not installed. Using mock mode.")
                self.llm = None
                return
            
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            model = model or os.getenv("OPENAI_MODEL", "gpt-5")
            
            if not api_key:
                print("Warning: OPENAI_API_KEY not set. Using mock mode.")
                self.llm = None
                return
            
            try:
                self.llm = ChatOpenAI(
                    model=model,
                    api_key=api_key,
                    temperature=self.temperature
                )
            except Exception as e:
                print(f"Warning: Failed to initialize OpenAI: {e}. Using mock mode.")
                self.llm = None
            
        elif provider == "gemini":
            if not HAS_GEMINI:
                print("Warning: langchain-google-genai not installed. Using mock mode.")
                self.llm = None
                return
            
            api_key = api_key or os.getenv("GOOGLE_API_KEY")
            model = model or os.getenv("GEMINI_MODEL", "gemini-3-pro")
            
            if not api_key:
                print("Warning: GOOGLE_API_KEY not set. Using mock mode.")
                self.llm = None
                return
            
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=model,
                    google_api_key=api_key,
                    temperature=self.temperature
                )
            except Exception as e:
                print(f"Warning: Failed to initialize Gemini: {e}. Using mock mode.")
                self.llm = None
        else:
            print(f"Warning: Unknown provider '{provider}'. Using mock mode.")
            self.llm = None
    
    def _build_messages(self, user_message: str, context: Optional[Dict] = None) -> List:
        """Build message list for LLM."""
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        
        # Add conversation history
        for msg in self.conversation_history[-10:]:  # Last 10 messages
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            else:
                messages.append(AIMessage(content=msg.content))
        
        # Add context if provided
        if context:
            context_str = self._format_context(context)
            user_message = f"{context_str}\n\nUser question: {user_message}"
        
        messages.append(HumanMessage(content=user_message))
        return messages
    
    def _format_context(self, context: Dict) -> str:
        """Format prediction context for LLM."""
        parts = ["[Prediction Results]"]
        
        if "composition" in context:
            comp_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in context["composition"].items())
            parts.append(f"Composition: {comp_str}")
        
        if "prediction" in context:
            pred = context["prediction"]
            parts.append(f"Predicted Tensile Strength: {pred.get('tensile_strength', 'N/A')} MPa")
            parts.append(f"Uncertainty: ±{pred.get('uncertainty', 'N/A')} MPa")
            if "confidence_interval" in pred:
                parts.append(f"95% CI: {pred['confidence_interval'][0]} - {pred['confidence_interval'][1]} MPa")
        
        if "key_features" in context:
            kf = context["key_features"]
            parts.append(f"\nKey Features:")
            parts.append(f"  VEC: {kf.get('VEC', 'N/A')}")
            parts.append(f"  Atomic Size Mismatch (δ): {kf.get('atomic_size_mismatch', 'N/A')}%")
            parts.append(f"  Mixing Enthalpy: {kf.get('mixing_enthalpy', 'N/A')} kJ/mol")
            parts.append(f"  Predicted Phase: {kf.get('predicted_phase', 'N/A')}")
        
        return "\n".join(parts)
    
    def chat(
        self,
        message: str,
        context: Optional[Dict] = None
    ) -> str:
        """
        Send a message and get a response.
        
        Args:
            message: User message
            context: Optional prediction context
        
        Returns:
            Assistant response
        """
        # Store user message
        self.conversation_history.append(
            ConversationMessage(role="user", content=message)
        )
        
        # If no LLM configured, use mock response
        if self.llm is None:
            response = self._mock_response(message, context)
        else:
            try:
                messages = self._build_messages(message, context)
                result = self.llm.invoke(messages)
                response = result.content
            except Exception as e:
                response = f"Error communicating with LLM: {str(e)}"
        
        # Store assistant response
        self.conversation_history.append(
            ConversationMessage(role="assistant", content=response)
        )
        
        return response
    
    def _mock_response(self, message: str, context: Optional[Dict] = None) -> str:
        """Generate mock response when LLM is not available."""
        message_lower = message.lower()
        
        if context and "prediction" in context:
            pred = context["prediction"]
            ts = pred.get("tensile_strength", 0)
            unc = pred.get("uncertainty", 0)
            
            if "explain" in message_lower or "tell" in message_lower:
                return (
                    f"Based on the ensemble of ML models, your Cu-based HEA has a predicted "
                    f"tensile strength of **{ts:.1f} ± {unc:.1f} MPa**.\n\n"
                    f"This prediction is based on thermodynamic features like VEC, atomic size "
                    f"mismatch, and mixing enthalpy calculated from your composition.\n\n"
                    f"To get higher tensile strength, consider:\n"
                    f"- Increasing elements that promote BCC phase (V, Cr, Mo)\n"
                    f"- Optimizing atomic size mismatch for solid solution strengthening\n"
                    f"- Adding Al or Ti for precipitation strengthening"
                )
            elif "improve" in message_lower or "increase" in message_lower or "higher" in message_lower:
                return (
                    f"To improve tensile strength from the current {ts:.1f} MPa, you could:\n\n"
                    f"1. **Add BCC stabilizers**: Elements like V, Cr, Mo, or W increase VEC "
                    f"towards the BCC region, which typically has higher strength.\n\n"
                    f"2. **Optimize atomic mismatch**: The solid solution strengthening effect "
                    f"is maximized when δ is around 4-6%.\n\n"
                    f"3. **Consider Al addition**: Small amounts of Al (5-10%) can introduce "
                    f"B2/NiAl precipitates that strengthen the alloy."
                )
        
        if "what is" in message_lower or "explain" in message_lower:
            if "hea" in message_lower or "entropy" in message_lower:
                return (
                    "**High Entropy Alloys (HEAs)** are multi-principal element alloys with 4 or more "
                    "elements in near-equiatomic proportions. Unlike traditional alloys with one "
                    "dominant element, HEAs leverage the high configurational entropy to stabilize "
                    "simple solid solution phases.\n\n"
                    "Key characteristics:\n"
                    "- High mixing entropy stabilizes single-phase structures\n"
                    "- Severe lattice distortion provides solid solution strengthening\n"
                    "- Sluggish diffusion slows phase transformations\n"
                    "- Cocktail effect leads to unexpected property combinations"
                )
            elif "vec" in message_lower:
                return (
                    "**Valence Electron Concentration (VEC)** is a key parameter for predicting "
                    "phase stability in HEAs:\n\n"
                    "- VEC < 6.87: BCC phase dominates\n"
                    "- VEC > 8.0: FCC phase dominates\n"
                    "- 6.87 < VEC < 8.0: Mixed BCC+FCC phases\n\n"
                    "VEC is calculated as the composition-weighted average of valence electrons "
                    "of all constituent elements."
                )
        
        # Default response
        return (
            "I'm the HEA Assistant! I can help you with:\n\n"
            "1. **Predicting properties**: Enter a composition like 'Cu20Fe20Ni20Cr20Co20'\n"
            "2. **Explaining results**: Ask me to explain any prediction\n"
            "3. **Optimizing alloys**: Ask how to improve specific properties\n"
            "4. **Learning**: Ask about HEA concepts like VEC, phases, or strengthening\n\n"
            "What would you like to know?"
        )
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history as list of dicts."""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.conversation_history
        ]
    
    def extract_composition(self, message: str) -> Optional[str]:
        """
        Extract composition formula from user message.
        
        Returns:
            Composition string if found, None otherwise
        """
        import re
        
        # Pattern for composition formulas
        # e.g., Cu20Fe20Ni20Cr20Co20 or CuFeNiCrCo
        pattern = r'\b([A-Z][a-z]?\d*){3,}\b'
        
        matches = re.findall(r'[A-Z][a-z]?\d*(?:\.\d+)?', message)
        if len(matches) >= 3:  # At least 3 elements for HEA
            return ''.join(matches)
        
        return None
    
    def is_prediction_request(self, message: str) -> bool:
        """Check if message is requesting a prediction."""
        message_lower = message.lower()
        prediction_keywords = [
            "predict", "calculate", "what is the", "tensile strength",
            "strength of", "properties of", "analyze"
        ]
        
        # Check for composition pattern
        has_composition = self.extract_composition(message) is not None
        
        # Check for keywords
        has_keyword = any(kw in message_lower for kw in prediction_keywords)
        
        return has_composition or has_keyword
