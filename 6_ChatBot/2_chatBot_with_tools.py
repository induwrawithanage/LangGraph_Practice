from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, ChatMessage ,HumanMessage
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import ToolNode

load_dotenv()

class BasicChat(TypedDict):
    messages : Annotated[list, add_messages]

search_tool =  TavilySearchResults(max_results=2)
tools = [search_tool]

llm = ChatGroq(model="llama-3.1-8b-instant")

llm_with_tools = llm.bind_tools(tools=tools)

def chabot(state: BasicChat):
    return {
        "messages": [llm_with_tools.invoke(state["messages"])]
    }


'''
if has some required tools in the last AI message then go to the tool node with 
the llm query and then execute the tool and get the results from it.
'''
def tool_router(state: BasicChat):
    last_message = state["messages"][-1]

    if(hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0):
        return "tool_node"
    else:
        return END

tool_node = ToolNode(tools = tools)

graph = StateGraph(BasicChat)
graph.add_node("chatbot",chabot)
graph.add_node("tool_node",tool_node)
graph.set_entry_point("chatbot")

graph.add_conditional_edges("chatbot",tool_router)
graph.add_edge("tool_node","chatbot")

app = graph.compile()

while True:
    user_input = input("User: ")
    # Fix condition
    if user_input.upper() in ["END", "EXIT"]:
        break
    # Call LangGraph
    result = app.invoke({
        "messages": [HumanMessage(content=user_input)]
    })
    print(result["messages"][-1].content)


