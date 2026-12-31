# ============================================================
# 1. IMPORTS
# ============================================================
import os                          # read environment variables
import sys                         # exit cleanly on errors
from dotenv import load_dotenv     # loads variables from the .env file
from crewai import Agent, Task, Crew


# ============================================================
# 2. LOAD THE API KEY FROM .env (never hard-code it)
# ============================================================
load_dotenv()  # reads .env and puts its values into os.environ

if not os.getenv("OPENAI_API_KEY"):
    sys.exit("Error: OPENAI_API_KEY not found. Add it to your .env file.")
# CrewAI reads OPENAI_API_KEY from the environment automatically.


# ============================================================
# 3. GET USER INPUT
# ============================================================
city = input("Which city do you want to visit? ").strip()

if not city:
    sys.exit("Error: please enter a city name.")


# ============================================================
# 4. DEFINE THE AGENT (role, goal, backstory, verbose=True)
# ============================================================
travel_planner = Agent(
    role="Travel Planner",
    goal=f"Recommend exactly 3 memorable places for a traveler to visit in {city}.",
    backstory=(
        "You are a well-traveled planner who has spent fifteen years "
        "designing city itineraries for tourists from around the world. "
        "You know both the famous landmarks and the local favorites, "
        "and you explain clearly why each place is worth a visit."
    ),
    verbose=True,   # print the agent's reasoning steps to the console
)


# ============================================================
# 5. DEFINE THE TASK (description + expected_output)
# ============================================================
suggest_places = Task(
    description=(
        f"Suggest exactly 3 places to visit in {city}. "
        "Choose a good mix of well-known and local spots."
    ),
    expected_output=(
        "A numbered list of exactly 3 places. Each item has the place name "
        "followed by a one- or two-sentence explanation of why to visit it."
    ),
    agent=travel_planner,   # the agent responsible for this task
)


# ============================================================
# 6. ASSEMBLE THE CREW
# ============================================================
crew = Crew(
    agents=[travel_planner],
    tasks=[suggest_places],
    verbose=True,
)


# ============================================================
# 7. RUN THE CREW AND PRINT THE RESULT
# ============================================================
result = crew.kickoff()

print("\n" + "=" * 60)
print(f"Top 3 places to visit in {city}:")
print("=" * 60)
print(result)