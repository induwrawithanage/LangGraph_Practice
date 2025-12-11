from dotenv import load_dotenv
from react_state import AgentState
from react_agent import react_agent, tools

load_dotenv()

def reason_node(state: AgentState):
    agent_outcome = react_agent.invoke(state)
    return {"agent_outcome": agent_outcome}

def act_node(state: AgentState):
    agent_action = state["agent_outcome"]

    tool_name = agent_action.tool
    tool_input = agent_action.tool_input

    tool_function = None
    for tool in tools:
        if tool.name == tool_name:
            tool_function = tool
            break
        else:
            output = f"Tool '{tool_name}' not found."
        return {"intermediate_steps":[(agent_action, str(output))]}
