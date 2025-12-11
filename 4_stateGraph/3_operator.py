from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END
import operator

class SimpleState(TypedDict):
    count: int
    sum: Annotated[int, operator.add]
    history: Annotated[List[int], operator.concat]

def increment(state: SimpleState) -> SimpleState:
    new_count = state["count"] + 1
    return {
        "count": new_count,
        "sum": new_count,         # will be merged using operator.add
        "history": [new_count]    # will be merged using operator.concat
    }

def should_continue(state: SimpleState):
    return "continue" if state["count"] < 5 else "stop"

graph = StateGraph(SimpleState)
graph.add_node("increment", increment)
graph.set_entry_point("increment")

graph.add_conditional_edges(
    "increment",
    should_continue,
    {
        "continue": "increment",
        "stop": END
    }
)

app = graph.compile()

state = {"count": 0, "sum": 0, "history": []}
print(app.invoke(state))
