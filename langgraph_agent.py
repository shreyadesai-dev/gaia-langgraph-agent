
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_google_genai import ChatGoogleGenerativeAI

from tools import web_search as existing_web_search
from tools import read_webpage as existing_read_webpage

from tools import wikipedia_read_table as existing_wikipedia_read_table

import json

import random

from langchain_core.messages import (
    AIMessage, # LLM's response or tool request
    HumanMessage, # user's question
    ToolMessage, # Result of tool execution
    SystemMessage, # Instructions defining how LLM should behave
)

import time

from gaia_utils import TaskType, classify_task, looks_reversed
from langgraph.errors import GraphRecursionError

from langchain_core.messages import AIMessage
from tools import find_noncommutative_elements

# 1. Configure Gemini LLM client
def create_model(api_key):
    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        api_key=api_key,
        timeout=45,
        max_retries=0,
    )



# 2. Adapt our existing smolagents tool for LangGraph
@tool
def web_search(query: str) -> str:
    """Search the web for factual information and evidence."""
    return existing_web_search.forward(query)

@tool
def read_webpage(url: str, keywords: str) -> str:
    """Read a public HTTPS webpage and extract passages relevant to keywords."""
    return existing_read_webpage.forward(url, keywords)

@tool
def wikipedia_read_table(title: str, section: str) -> str:
    """
    Read tables from a Wikipedia article.

    Use this tool for questions involving Wikipedia tables,
    discographies, albums, years, or counts.

    Args:
        title: Exact Wikipedia article title.
        section: Section containing the relevant table.
    """
    return existing_wikipedia_read_table.forward(
        title=title,
        section=section,
    )


def execute_tools_with_cache(state, tool_node):
    messages = state["messages"]

    # The latest AI message contains the requested tool calls.
    current_calls = messages[-1].tool_calls

    # Build a lookup of previously completed tool calls.
    previous_calls = {}

    # iterate over message history except the last message 
    # Eg. previous_calls = {
      #     "call_1": (
      #         "web_search",
      #         '{"query": "Mercedes Sosa"}'
      #     )
      # }
    for message in messages[:-1]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                key = (
                    call["name"],
                    json.dumps(call["args"], sort_keys=True), # json.dumps() serializes to string
                )
                previous_calls[call["id"]] = key

    cache = {}

    for message in messages[:-1]:
        if isinstance(message, ToolMessage):
            key = previous_calls.get(message.tool_call_id)

            # Don't cache failed tool executions.
            if key and message.status != "error":
                cache[key] = message.content

    results = []

    for call in current_calls:
        key = (
            call["name"],
            json.dumps(call["args"], sort_keys=True),
        )

        if key in cache:
            # Reuse the content, but use the NEW tool call ID.
            result = ToolMessage(
                content=cache[key],
                name=call["name"],
                tool_call_id=call["id"],
            )
        else:
            # Execute the tool normally.
            tool_result = tool_node.invoke({ # tool node would expect an AI message with tool call requests
                "messages": [
                    AIMessage(content="", tool_calls=[call])
                ]
            })

            result = tool_result["messages"][0]

            # Also reuse successful results within this batch.
            if result.status != "error":
                cache[key] = result.content

        results.append(result)

    return {"messages": results}



def tool_call_key(call):
    return (
        call["name"],
        json.dumps(call["args"], sort_keys=True),
    )



def route_after_tools(state: MessagesState):
    call_counts = {}
    total_calls = 0

    for message in state["messages"]:
        if not isinstance(message, AIMessage):
            continue

        for call in message.tool_calls:
            total_calls += 1

            key = tool_call_key(call)
            call_counts[key] = call_counts.get(key, 0) + 1

            if call_counts[key] >= 3: # number of requests for each unique tool and argument combination
                return "finalize"

    if total_calls >= 5: # total number of tool requests, including duplicates.
        return "finalize"

    return "agent"


def preprocess_question(question, task_type):
    if (
        task_type == TaskType.LOCAL_REASONING
        and looks_reversed(question)
    ):
        return question[::-1]

    return question

# 3. Build the LangGraph agent
def create_agent(model, task_type=TaskType.WEB_RESEARCH):

    # NEW: Local reasoning tasks don't need external tools.
    if task_type == TaskType.LOCAL_REASONING:

        def reason(state: MessagesState):
          question = state["messages"][-1].content

          # Use deterministic computation when the question
          # explicitly asks for elements involved in
          # noncommutative pairs in an operation table.
          if (
              isinstance(question, str)
              and "|" in question
              and "commutativ" in question.lower()
              and "counter-example" in question.lower()
              and "elements" in question.lower()
          ):
              answer = find_noncommutative_elements(question)

              return {
                  "messages": [
                      AIMessage(content=answer)
                  ]
              }

          # Otherwise, use Gemini for general local reasoning.
          system_message = SystemMessage(
              content=(
                  "You are solving a reasoning question. "
                  "All necessary information is provided in the question. "
                  "Reason carefully and check your work. "
                  "Return ONLY the exact requested answer, "
                  "without explanations, markdown, or extra text."
              )
          )

          response = model.invoke(
              [system_message] + state["messages"]
          )

          return {"messages": [response]}



        builder = StateGraph(MessagesState)

        builder.add_node("agent", reason) # "agent" node will execute reason()
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)

        return builder.compile()

    # EXISTING: Select tools for research tasks.
    if task_type == TaskType.WIKIPEDIA_TABLE:
        tools = [wikipedia_read_table]
    else:
        tools = [web_search, read_webpage]

    model_with_tools = model.bind_tools(tools) # which tools Gemini will have access to 

    def call_model(state: MessagesState):
        system_message = SystemMessage(
            content=(
                "You are solving GAIA benchmark questions. "
                "Use available tools when external evidence is needed. "
                "For research questions, begin with a short, broad search query. "
                "Avoid combining many quoted phrases in one search. "
                "If a search returns a potentially relevant webpage URL, "
                "use read_webpage to inspect it rather than repeatedly "
                "searching with slightly different queries. "
                "Prefer information from original sources. "
                "Do not invent facts or evidence. "
                "Follow the question's instructions carefully. "
                "Return ONLY the exact requested answer, "
                "without explanations, markdown, or extra text."
                "When a webpage cannot be accessed, "
                "look for alternative reliable sources. "
                "Follow relevant referenced links when additional "
                "evidence is needed. "
                "Do not treat a failed tool response as evidence. "
                "Never invent missing facts. "
                "If a web search identifies a relevant webpage, "
                "read that webpage before issuing similar searches. "
                "Reformulate search queries only when existing "
                "results are insufficient. "
                "When reading webpages, provide keywords as "
                "comma-separated terms, not quoted search queries. "
                "For historical questions, use sources matching "
                "the requested date or year. "
                "Use facts discovered in earlier tool responses "
                "to formulate more targeted follow-up searches. "
                "Verify each part of the requested answer "
                "against retrieved evidence before responding. "
            )
        )

        # LangGraph's MessagesState has a built-in reducer called add_messages, which automatically merges new messages into the existing history.
        response = model_with_tools.invoke( # We pass the entire history to the model
            [system_message] + state["messages"]
        )
        return {"messages": [response]}

    def finalize(state: MessagesState):
        instruction = HumanMessage(
            content=(
                "The tool execution limit has been reached. "
                "Do not request any more tools. "
                "Answer using only the evidence already retrieved. "
                "Do not guess or invent missing information. "
                "If evidence is insufficient, return UNKNOWN. "
                "Return ONLY the exact requested answer, "
                "without explanations or markdown."
            )
        )

        response = model.invoke(
            state["messages"] + [instruction]
        )

        return {"messages": [response]}

    tool_node = ToolNode(tools) # prebuilt Langraph component responsible for executing tools

    def call_tools(state: MessagesState):
        return execute_tools_with_cache(state, tool_node)

    builder = StateGraph(MessagesState)

    builder.add_node("agent", call_model)
    builder.add_node("tools", call_tools)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "agent")

    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "agent": "agent",
            "finalize": "finalize",
        },
    )

    builder.add_edge("finalize", END)

    return builder.compile()



def extract_answer(message):
    if isinstance(message.content, str):
        return message.content.strip()

    if isinstance(message.content, list):
        return "".join(
            block.get("text", "")
            for block in message.content
            if isinstance(block, dict)
            and block.get("type") == "text"
        ).strip()

    return ""



def run_with_retry(graph, question, max_retries=1):
    for attempt in range(max_retries + 1):
        try:
            return list(
                graph.stream(
                    {"messages": [("user", question)]},
                    config={"recursion_limit": 15},
                    stream_mode="updates",
                )
            )

        except Exception as exc:
            is_503 = (
                "503" in str(exc)
                and "UNAVAILABLE" in str(exc)
            )

            if not is_503 or attempt == max_retries:
                raise

            delay = 3 + random.uniform(0, 2)

            print(
                f"Gemini unavailable. "
                f"Retrying after {delay:.1f}s..."
            )

            time.sleep(delay)



def run_langgraph_task(task, graph, attachment_content=None,):
    task_type = classify_task(task)
    start = time.monotonic()

    record = {
        "task_id": task["task_id"],
        "task_type": task_type.value,
        "question": task["question"],
        "answer": "",
        "status": "pending",
        "latency_seconds": 0.0,
        "input_tokens": None,
        "output_tokens": None,
        "tool_calls": [],
        "tool_call_count": 0,
        "error": "",
    }

    if (
        task_type == TaskType.VIDEO
        or (
            task_type == TaskType.ATTACHMENT
            and attachment_content is None
        )
    ):
      record["status"] = "unsupported"
      record["latency_seconds"] = round(
          time.monotonic() - start, 2
      )
      return record

    input_tokens = 0
    output_tokens = 0
    has_token_usage = False
    final_message = None

    try:
        processed_question = preprocess_question(
            task["question"],
            task_type,
        )

        if attachment_content is not None:
            processed_question = attachment_content

        for event in run_with_retry(
            graph,
            processed_question,
        ):
            for node_name, update in event.items():
                for message in update.get("messages", []):
                    if not isinstance(message, AIMessage):
                        continue

                    # Track every model-requested tool call.
                    for call in message.tool_calls:
                        record["tool_calls"].append(call["name"])

                        print(
                            "Tool request:",
                            call["name"],
                            call["args"]
                        )

                    # Collect model token usage.
                    usage = message.usage_metadata

                    if usage:
                        has_token_usage = True
                        input_tokens += usage.get("input_tokens", 0)
                        output_tokens += usage.get("output_tokens", 0)

                    # The most recent AI message may be the final answer.
                    if not message.tool_calls:
                        final_message = message

        if final_message is not None:
            record["answer"] = extract_answer(final_message)
            record["status"] = (
                "success" if record["answer"]
                else "empty_answer"
            )
        else:
            record["status"] = "empty_answer"

    except GraphRecursionError as exc:
        record["status"] = "max_steps_error"
        record["answer"] = "UNKNOWN"
        record["error"] = str(exc)

    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"

    finally:
        record["tool_call_count"] = len(record["tool_calls"])

        if has_token_usage:
            record["input_tokens"] = input_tokens
            record["output_tokens"] = output_tokens

        record["latency_seconds"] = round(
            time.monotonic() - start, 2
        )

    return record


