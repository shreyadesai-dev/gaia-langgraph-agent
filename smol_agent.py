
import time

from smolagents import OpenAIModel, ToolCallingAgent

from gaia_utils import TaskType, classify_task

from tools import (
    web_search,
    read_webpage,
    wikipedia_search,
    wikipedia_read_full,
    wikipedia_read_table,
)


def create_model(api_key):
    return OpenAIModel(
        model_id="gemini-3.1-flash-lite",
        api_base=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        ),
        api_key=api_key,
        client_kwargs={
            "timeout": 45.0,
            "max_retries": 0,
        },
    )


def get_tools(task_type):
    if task_type == TaskType.WIKIPEDIA_TABLE:
        return [
            wikipedia_read_table,
        ]

    if task_type == TaskType.WEB_RESEARCH:
        return [
            web_search,
            read_webpage,
            wikipedia_search,
            wikipedia_read_full,
        ]

    if task_type == TaskType.LOCAL_REASONING:
        return []

    return []



def create_agent(task_type, model):
    tools = get_tools(task_type)

    return ToolCallingAgent(
        tools=tools,
        model=model,
        max_steps=5,
        instructions="""
        Solve the question using the available tools.

        TOOL USAGE:
        1. Use search to identify the relevant source.
        2. Once an article is found, read its content.
        3. For Wikipedia tables, lists, discographies
           or counts, use wikipedia_read_table.
        4. Do not repeat the same search query.
        5. If a search fails, try a meaningfully
           different approach rather than repeating it.

        ANSWERING:
        Base answers on retrieved evidence.
        If asked for a count, return only the number.
        Do not invent facts.
        If evidence is unavailable, return UNKNOWN.

        Return only the exact final answer.
        """,
    )



class SmolGAIAAgent:

    def __init__(self, agent):
        self.agent = agent

    
    def run(self, question: str, file_path=None):
        if file_path is not None:
            raise NotImplementedError(
                "Attachment processing not implemented."
            )

        result = self.agent.run(
            question + """

            Solve using available tools.
            Do not invent evidence.
            Use reliable evidence when needed.
            Avoid redundant searches.
            Return ONLY the final answer.
            """,
            reset=True,
            return_full_result=True,
        )

        tool_calls = []

        for step in self.agent.memory.steps:
            calls = getattr(step, "tool_calls", None)

            if not calls:
                continue

            for call in calls:
                if isinstance(call, dict):
                    name = call.get("name")

                    if not name:
                        name = call.get(
                            "function", {}
                        ).get("name")
                else:
                    name = getattr(call, "name", None)

                    if not name:
                        function = getattr(
                            call, "function", None
                        )
                        name = getattr(
                            function, "name", None
                        )

                if name and name != "final_answer":
                    tool_calls.append(name)

        usage = result.token_usage

        state = result.state
        status = getattr(state, "value", state)

        return {
            "answer": str(result.output or "").strip(),
            "status": str(status).lower(),
            "input_tokens": (
                usage.input_tokens if usage else None
            ),
            "output_tokens": (
                usage.output_tokens if usage else None
            ),
            "tool_calls": tool_calls,
            "tool_call_count": len(tool_calls),
        }


def run_routed_task(task, model):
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

    if task_type in {
        TaskType.VIDEO,
        TaskType.ATTACHMENT,
    }:
        record["status"] = "unsupported"
        return record

    try:
        routed_agent = create_agent(
            task_type=task_type,
            model=model,
        )

        runner = SmolGAIAAgent(routed_agent)
        result = runner.run(task["question"])
        record.update(result)

        if record["status"] == "max_steps_error":
            record["answer"] = "UNKNOWN"

        if (
            record["status"] == "success"
            and not record["answer"]
        ):
            record["status"] = "empty_answer"

    except Exception as exc:
        record["status"] = "error"
        record["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    finally:
        record["latency_seconds"] = round(
            time.monotonic() - start, 2
        )

    return record
