# HEA Multi-Agent Property Prediction System

AI-powered multi-agent system for predicting tensile strength of Cu-based High Entropy Alloys.

## Features

- 🤖 **Multi-Agent Architecture**: Conversational, Workflow, and Ensemble agents
- 🔬 **ML Ensemble**: Random Forest, XGBoost, Neural Network, SVR
- 💬 **Chat Interface**: Natural language interaction
- 📊 **Visualizations**: Feature importance, prediction confidence

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment
copy .env.example .env
# Edit .env with your API keys

# Train models
python -m src.ml.train

# Run the application
python -m uvicorn src.api.main:app --reload
```

Open http://localhost:8000 in your browser.

## Configuration

Set your LLM API keys in `.env`:
```
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_gemini_key
LLM_PROVIDER=openai  # or 'gemini'
```

## Project Structure

```
src/
├── agents/      # Multi-agent system
├── data/        # Dataset & feature engineering
├── ml/          # Machine learning models
├── api/         # FastAPI backend
└── frontend/    # Web UI
```

## License

MIT License - Research Use
