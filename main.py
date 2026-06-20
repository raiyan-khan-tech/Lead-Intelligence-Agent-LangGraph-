import os
from typing import TypedDict, Annotated, List, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, END
from tavily import TavilyClient

load_dotenv()

# --- 1. PYDANTIC SCHEMAS (The Data Contracts) ---

class ResearchFinding(BaseModel):
    source_url: str
    snippet: str
    relevance_score: float = Field(description="0 to 1 score of how useful this is for a tech pitch")

class ResearchOutput(BaseModel):
    findings: List[ResearchFinding]
    is_sufficient: bool = Field(description="True if we found enough technical details to write a pitch")

class TechnicalHook(BaseModel):
    challenge: str = Field(description="The specific technical problem identified")
    tool_or_system: str = Field(description="The stack or framework they are using")
    inefficiency_reasoning: str = Field(description="Logic on why their current setup is suboptimal")
    confidence: Literal["low", "medium", "high"]

class EmailDraft(BaseModel):
    subject_line: str
    body: str
    word_count: int

# --- 2. THE SHARED STATE (The Notebook) ---

class AgentState(TypedDict):
    company_url: str
    research_data: ResearchOutput
    tech_hook: TechnicalHook
    final_pitch: EmailDraft

# --- 3. INITIALIZATION ---

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
# Using the standard model string for compatibility
llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)

# --- 4. THE AGENTS (Now with Structured Output) ---

def research_agent(state: AgentState):
    """Searches and returns structured research findings."""
    query = f"{state['company_url']} engineering blog tech stack"
    search_results = tavily.search(query=query, search_depth="advanced")
    
    # We ask the LLM to filter the raw search results into our Pydantic Schema
    structured_llm = llm.with_structured_output(ResearchOutput)
    
    prompt = f"From these search results, extract the most relevant technical findings for {state['company_url']}: {search_results}"
    research_output = structured_llm.invoke(prompt)
    
    return {"research_data": research_output}

def analysis_agent(state: AgentState):
    """Analyzes findings to produce a structured Technical Hook."""
    structured_llm = llm.with_structured_output(TechnicalHook)
    
    findings_str = str(state['research_data'].findings)
    prompt = f"Analyze these findings: {findings_str}. Identify a specific technical inefficiency or challenge."
    
    hook = structured_llm.invoke(prompt)
    return {"tech_hook": hook}

def writer_agent(state: AgentState):
    """Drafts the final email using the structured hook."""
    structured_llm = llm.with_structured_output(EmailDraft)
    
    hook = state['tech_hook']
    prompt = f"Write a professional outreach email. Challenge: {hook.challenge}, System: {hook.tool_or_system}. Keep it under 100 words."
    
    email = structured_llm.invoke(prompt)
    return {"final_pitch": email}

# --- 5. THE GRAPH ---

workflow = StateGraph(AgentState)

workflow.add_node("researcher", research_agent)
workflow.add_node("analyst", analysis_agent)
workflow.add_node("writer", writer_agent)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "writer")
workflow.add_edge("writer", END)

app = workflow.compile()

# --- 6. RUN AND VIEW CLEAN OUTPUT ---

if __name__ == "__main__":
    # Test with GP as per Mr. Habib's feedback
    company = "https://www.grameenphone.com"
    print(f"🚀 Running Production-Grade Audit for: {company}\n")
    
    result = app.invoke({"company_url": company})
    
    print("--- STRUCTURED TECH HOOK ---")
    print(f"System Identified: {result['tech_hook'].tool_or_system}")
    print(f"Challenge: {result['tech_hook'].challenge}")
    print(f"Confidence: {result['tech_hook'].confidence.upper()}")
    
    print("\n--- FINAL EMAIL DRAFT ---")
    print(f"Subject: {result['final_pitch'].subject_line}")
    print(f"Body: {result['final_pitch'].body}")