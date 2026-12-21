"""LangGraph AI agent that chooses between document search and calculator tools."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config import get_chat_model
from prompts import SYSTEM_PROMPT
from tools import calculate, search_financial_documents

TOOLS = [search_financial_documents, calculate]
RECURSION_LIMIT = 10


def extract_answer_text(content):
    """Convert the LLM message content into a clean string."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                text_parts.append(str(item["text"]))
        return "\n".join(text_parts).strip()

    return str(content).strip()


def build_agent():
    """Build and compile the LangGraph tool-calling workflow."""
    # 1. Initialize the OpenAI chat model
    llm = get_chat_model(temperature=0.0)

    # 2. Bind both tools so the LLM can decide which tool to call
    llm_with_tools = llm.bind_tools(TOOLS)

    # 3. Create the agent node function
    def call_agent(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for message in state["messages"]:
            messages.append(message)

        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # 4. Create the LangGraph workflow
    workflow = StateGraph(MessagesState)

    # 5. Add the agent node
    workflow.add_node("agent", call_agent)

    # 6. Add the tool execution node
    tool_node = ToolNode(TOOLS)
    workflow.add_node("tools", tool_node)

    # 7. Connect START to agent, and tools back to agent
    workflow.add_edge(START, "agent")
    workflow.add_edge("tools", "agent")

    # 8. Add conditional routing: go to tools if LLM asks for a tool, else END
    workflow.add_conditional_edges("agent", tools_condition)

    # 9. Compile the graph
    compiled_graph = workflow.compile()
    return compiled_graph


def run_agent(question):
    """Run the LangGraph agent for one user question and return the final answer."""
    if not question or question.strip() == "":
        raise ValueError("Please enter a valid financial question.")

    agent_graph = build_agent()
    user_message = HumanMessage(content=question.strip())

    # 10. Execute the graph with a recursion limit to prevent infinite loops
    try:
        result = agent_graph.invoke(
            {"messages": [user_message]},
            config={"recursion_limit": RECURSION_LIMIT},
        )
    except GraphRecursionError as error:
        raise RuntimeError(
            "The assistant exceeded the maximum number of reasoning steps while "
            "processing your question. Please try rephrasing it."
        ) from error
    except Exception as error:
        raise RuntimeError(f"Agent execution failed: {error}") from error

    # 11. Find the last AI message without tool calls and return its text
    messages = result.get("messages", [])
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            answer_text = extract_answer_text(message.content)
            if answer_text != "":
                return answer_text

    raise RuntimeError("The assistant did not produce a final response.")
