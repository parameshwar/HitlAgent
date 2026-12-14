from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph,START,END
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt,Command
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage,SystemMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

llm_model = ChatAnthropic(model="claude-haiku-5-5")


@tool
def buy_stock(symbol:str,quantity:int):
    """
    simulate purchasing a given quantity of shares of a particular symbol

    HUMAN-IN-THE-LOOP:
    Before confirmation of buying the stock, this tool will interrupt and wait for a decision given by the human
    """
    decision = interrupt(f"Do you approve this action, {symbol} shares of {quantity}  (yes/no) ?")

    # When you resume, Command(resume=...) returns that value here
    if isinstance(decision,str) and decision.lower() == "yes":
        return {
            "status":"success",
            "message":f"Purchase order placed for {symbol} of quantity {quantity}"
        }
    else:
        return {
            "status":"cancelled",
            "message":f"Purchase order for {symbol} of quantity {quantity} cancelled"
    }

tools =[buy_stock]

llm_with_tools = llm_model.bind_tools(tools=tools)

class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]

def chatnode(state:ChatState):
    messages =[SystemMessage(content=( "You are a helpful Agentic Chatbot with access to tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `buy_stock` when the user wants to purchase a stock.\n")),
            *state["messages"]]
    response = llm_with_tools.invoke(messages)
    return {"messages":[response]}
    

tool_node = ToolNode(tools=tools)

graph = StateGraph(ChatState)


graph.add_node("chatnode",chatnode)
graph.add_node("tools",tool_node)

graph.add_edge(START,"chatnode")
graph.add_conditional_edges("chatnode",tools_condition)
graph.add_edge("tools","chatnode")

checkpoint = MemorySaver()

chatbot = graph.compile(checkpointer=checkpoint)


config = {"configurable": {"thread_id": "thread-1"}}

user_input = "Buy 10 shares of APPl stock"

result = chatbot.invoke({"messages":[HumanMessage(content=(user_input))]},config=config)

interrupts = result.get("__interrupt__",[])

if interrupts:
    question_to_human = interrupts[0].value
    print(f"HITL:{question_to_human}")
    decision = input(f"{question_to_human}").strip().lower()

    resumed = chatbot.invoke(Command(resume=decision), config=config, version="v2")
    print(resumed["messages"][-1].content)

