import uuid
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.types import Command, interrupt
from typing import TypedDict, Annotated, List
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Load environment
load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant")


# ------------------------
# STATE DEFINITION
# ------------------------
class State(TypedDict):
    linkedIn_topic: str
    generated_post: Annotated[List[AIMessage], add_messages]
    human_feedback: Annotated[List[str], add_messages]


# ------------------------
# MODEL NODE
# ------------------------
def model(state: State):
    print("\n[model] Generating LinkedIn post...")

    topic = state["linkedIn_topic"]
    feedback = state["human_feedback"]

    prompt = f"""
    LinkedIn topic: {topic}
    Human Feedback: {feedback}
    Generate a structured, professional, and engaging LinkedIn post.
    """

    response = llm.invoke([
        SystemMessage(content="You are an expert LinkedIn content writer."),
        HumanMessage(content=prompt),
    ])

    final_post = response.content
    print(f"[model] Generated Post:\n{final_post}\n")

    return {
        "generated_post": [AIMessage(content=final_post)],
        "human_feedback": feedback,
    }


# ------------------------
# HUMAN FEEDBACK NODE
# ------------------------
def human_feedback_node(state: State):
    print("\n[human_feedback] Waiting for human feedback...")

    generated_post = state["generated_post"]

    # Pause execution and ask the user
    user_feedback = interrupt({
        "generated_post": generated_post,
        "message": "Provide feedback or type 'done' to finalize."
    })

    print(f"[human_feedback] Received: {user_feedback}")

    if user_feedback.lower() == "done":
        return Command(
            update={"human_feedback": state["human_feedback"] + ["Finalised"]},
            goto="end_node"
        )

    # Add feedback and return to model
    return Command(
        update={"human_feedback": state["human_feedback"] + [user_feedback]},
        goto="model"
    )


# ------------------------
# END NODE
# ------------------------
def end_node(state: State):
    print("\n[end_node] Process finished!")
    print("Final Post:", state["generated_post"][-1].content)
    print("Feedback:", state["human_feedback"])
    return state


# ------------------------
# BUILD GRAPH
# ------------------------
graph = StateGraph(State)

graph = StateGraph(State)

graph.add_node("model", model)
graph.add_node("human_feedback_node", human_feedback_node)   # renamed
graph.add_node("end_node", end_node)

graph.add_edge(START, "model")
graph.add_edge("model", "human_feedback_node")               # renamed

graph.set_finish_point("end_node")


checkpoint = MemorySaver()
app = graph.compile(checkpointer=checkpoint)


# ------------------------
# RUN PROGRAM
# ------------------------
thread_config = {"configurable": {"thread_id": uuid.uuid4()}}

linkedIn_topic = input("Enter LinkedIn post topic: ")

initial_state = {
    "linkedIn_topic": linkedIn_topic,
    "generated_post": [],
    "human_feedback": [],
}

print("\n--- Starting LinkedIn Post Generator ---\n")

for chunk in app.stream(initial_state, config=thread_config):
    for node_id, value in chunk.items():

        if node_id == "__interrupt__":
            # Ask user repeatedly for feedback
            while True:
                fb = input("Your feedback (or 'done'): ")
                response = app.invoke(Command(resume=fb), config=thread_config)

                # Stop feedback loop if user finished
                if fb.lower() == "done":
                    break
