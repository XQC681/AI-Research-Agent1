"""The research agent: one CrewAI agent + one DuckDuckGo search tool."""
import os
from datetime import date

# Turn off CrewAI's telemetry and tracing prompts (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


@tool("DuckDuckGo Search")
def web_search(query: str) -> str:
    """Search the web. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as error:
        return f"Search failed: {error}. Try a different query."
    if not results:
        return "No results found. Try a different query."
    # Keep results short so we stay inside Groq's free tier limits
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    """Research the topic and return a report in Markdown."""
    llm = LLM(
        model="groq/openai/gpt-oss-120b",  # "groq/" tells CrewAI which provider to use
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
        reasoning_effort="low",
        num_retries=3,  # retry if Groq says we are going too fast
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Research a topic on the web and write an accurate, clear report",
        backstory="You are a careful researcher. You only state what your sources support.",
        tools=[web_search],
        llm=llm,
        max_iter=6,  # limits how many steps the agent can take
        allow_delegation=False,
        verbose=True,  # shows the agent's steps in the Streamlit Cloud logs
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use the search tool 2 to 3 times with different queries, then write the report. "
            "Never invent facts or links."
        ),
        expected_output=(
            "A Markdown report of 500 to 700 words with these sections: Title, "
            "Introduction, Key Findings, Analysis, Conclusion, Sources "
            "(only URLs returned by the search tool)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task])
    result = crew.kickoff(inputs={"topic": topic, "today": date.today().isoformat()})
    return result.raw
