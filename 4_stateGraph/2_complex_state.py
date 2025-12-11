from typing import TypedDict,List
from langgraph.graph import StateGraph, END

class SimpleState(TypedDict):
    count: int
    sum: int
    history: List[int]

def increment(state: SimpleState) -> SimpleState:
    # return partial state updates
    new_count = state["count"] + 1
    return {
        "count": state["count"] + 1,
        "sum": state["sum"] + new_count,
        "history": state["history"] + [new_count]
    }

def should_continue(state: SimpleState):
    if state['count'] < 5:
        return "continue"
    else:
        return "stop"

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

state = {"count": 0,"sum": 0,"history":[]}

print(app.invoke(state))
