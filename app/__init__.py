"""NL Analytics Agent, in an MVC + services layout.

models/       data shapes: plan and state, responses, API requests, chart specs
views/        the Streamlit UI
controllers/  the HTTP API
services/     the agent (graph, nodes, prompts, LLM), its tools and safety layers
"""
