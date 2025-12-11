from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant")

GENERATE_POST = "generate_post"
GET_REVIEW_DECISION = "get_review_decision"
POST = "post"
COLLECT_FEEDBACK = "collect_feedback"

class State(TypedDict):
    messages: Annotated[list, add_messages]

def generate_post(state: State):
    return {
        "messages": [llm.invoke(state["messages"])]
    }

def post(state: State):
    post_content = state["messages"][-1].content
    print("\nYour post posted:\n")
    print(post_content)
    return {}   # <-- Important

def get_review_decision(state: State):
    post_content = state["messages"][-1].content
    print("\nThis is your current posted content:\n")
    print(post_content)

    decision = input("\nDo you want to give feedback? (yes/no): ").lower()

    if decision == "yes":
        return COLLECT_FEEDBACK
    else:
        return POST

def collect_feedback(state: State):
    feedback_text = input("Enter your feedback: ")
    return {
        "messages": [HumanMessage(content=feedback_text)]
    }

graph = StateGraph(State)

graph.add_node(GENERATE_POST, generate_post)
graph.add_node(GET_REVIEW_DECISION, get_review_decision)
graph.add_node(POST, post)
graph.add_node(COLLECT_FEEDBACK, collect_feedback)

graph.add_conditional_edges(
    GENERATE_POST,
    get_review_decision,
    {
        COLLECT_FEEDBACK: COLLECT_FEEDBACK,
        POST: POST
    }
)

graph.add_edge(COLLECT_FEEDBACK, GENERATE_POST)
graph.add_edge(POST, END)

graph.set_entry_point(GENERATE_POST)

app = graph.compile()

user_input = input("User: ")

app.invoke({
    "messages": [HumanMessage(content=user_input)]
})
