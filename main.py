
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from chains import reflection_chain, generation_chain

load_dotenv()


class MassageGraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

REFLECT = "reflect"
GENERATE = "generate"

def generation_node(state: MassageGraphState):
    return {"messages": [generation_chain.invoke({"messages": state["messages"]})] }

def reflection_node(state: MassageGraphState):
    result = reflection_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=result.content)]}

builder = StateGraph(state_schema=MassageGraphState)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)

def should_reflect(state: MassageGraphState):
    if len(state["messages"]) >= 6:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE, should_reflect, path_map={END: END, REFLECT: REFLECT})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
#print(graph.get_graph().draw_mermaid())
#print("\n")
#print(graph.get_graph().draw_ascii())


def main():
    print("Hello from langgraph-reflection!\n")
    inputs = {"messages": [HumanMessage(content="Write a interesting tweet about AI replacing human workers.")]}
    result = graph.invoke(inputs)
    print(result)

if __name__ == "__main__":
    main()
