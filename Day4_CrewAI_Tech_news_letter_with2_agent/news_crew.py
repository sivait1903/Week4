import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool


def validate_newsletter(output):
    """Accept only a newsletter containing exactly five non-empty lines."""
    text = output.raw.strip()
    lines = text.splitlines()

    if len(lines) != 5 or any(not line.strip() for line in lines):
        return (
            False,
            "Rewrite the newsletter as exactly 5 non-empty lines. "
            "Line 1: newsletter title and date. "
            "Lines 2, 3, and 4: one technology story each, with its source URL. "
            "Line 5: a short closing takeaway. "
            "Do not include blank lines, code fences, or extra commentary.",
        )

    return True, text


def main():
    # Load the .env file beside this script.
    env_path = Path(__file__).resolve().parent / ".env"

    if not env_path.is_file():
        raise SystemExit(f".env file not found: {env_path}")

    load_dotenv(dotenv_path=env_path, override=True)

    required_keys = ("OPENAI_API_KEY", "SERPER_API_KEY")
    missing_keys = [
        name
        for name in required_keys
        if not os.getenv(name, "").strip()
    ]

    if missing_keys:
        raise SystemExit(
            "Missing environment variables: "
            + ", ".join(missing_keys)
            + ". Add them to your .env file."
        )

    # Remove accidental surrounding whitespace without printing the keys.
    for name in required_keys:
        os.environ[name] = os.environ[name].strip()

    today = datetime.now().astimezone().date().isoformat()
    model_name = os.getenv("MODEL", "").strip() or "openai/gpt-4.1-mini"

    llm = LLM(
        model=model_name,
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0,
    )

    search_tool = SerperDevTool()

    researcher = Agent(
        role="Technology News Researcher",
        goal=(
            "Find three important technology news stories published today "
            "and provide accurate summaries with source links."
        ),
        backstory=(
            "You are a careful technology journalist. You use web search "
            "to identify significant stories, compare reporting, check "
            "publication dates, and avoid duplicates or unsupported claims."
        ),
        tools=[search_tool],
        llm=llm,
        allow_delegation=False,
        max_iter=6,
        max_retry_limit=0,
        verbose=True,
    )

    writer = Agent(
        role="Technology Newsletter Writer",
        goal=(
            "Turn the supplied research into a clear newsletter containing "
            "exactly five non-empty lines."
        ),
        backstory=(
            "You are a concise newsletter editor. You work only from the "
            "Researcher's supplied findings. You preserve source links, "
            "avoid inventing information, and follow formatting rules."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    research_task = Task(
        description=(
            f"Today's date is {today}, using the computer's local date. "
            "Use your web search tool to find the top 3 distinct technology "
            "news stories published today. Rank them by significance, "
            "freshness, and the reliability of the reporting; do not claim "
            "that the ranking is objective. "
            "Check publication dates using the available search results. "
            "For each story provide its headline, publication date, source "
            "name, source URL, a short factual summary, and why it matters. "
            "Do not invent stories, dates, URLs, or details. "
            "If fewer than three stories from today can be verified, "
            "use the most recent available stories and label their dates. "
            "If a search fails because of an authorization error, do not "
            "keep repeating the same request. Clearly report the failure "
            "instead of inventing a news report."
        ),
        expected_output=(
            "Three numbered technology news briefs, each containing a "
            "headline, publication date, source name, source URL, factual "
            "summary, and significance. Clearly label older stories. "
            "If research cannot be completed, explicitly report the failure."
        ),
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Use only the Researcher's output supplied in your task context. "
            "You have no search tools. Do not invent facts or source URLs. "
            "Produce exactly 5 non-empty lines:\n"
            f"Line 1: Tech Brief | {today}\n"
            "Line 2: First story: concise summary followed by its source URL.\n"
            "Line 3: Second story: concise summary followed by its source URL.\n"
            "Line 4: Third story: concise summary followed by its source URL.\n"
            "Line 5: One brief takeaway grounded in the supplied research.\n"
            "Preserve the publication date of any story not published today. "
            "Each story must occupy one physical line. "
            "Do not include blank lines, code fences, a preface, or any "
            "additional commentary. "
            "If research failed or a story is unavailable, state that "
            "honestly on the corresponding story line. Never fill gaps "
            "with invented news or links."
        ),
        expected_output=(
            "Exactly 5 non-empty lines: one title-and-date line, three "
            "story lines with source URLs when available, and one closing "
            "takeaway. If research failed, explicitly state the limitation "
            "within those same five lines. No additional lines."
        ),
        agent=writer,
        context=[research_task],
        guardrail=validate_newsletter,
        guardrail_max_retries=2,
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    newsletter = result.raw.strip()

    lines = newsletter.splitlines()

    if len(lines) != 5 or any(not line.strip() for line in lines):
        raise RuntimeError(
            "The final newsletter did not contain exactly five non-empty lines."
        )

    print(newsletter)


if __name__ == "__main__":
    main()