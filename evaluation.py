
import csv
import json
from pathlib import Path


def evaluate_agent(
    questions,
    run_task,
    max_questions=2,
    output_file="/content/smolagents_results.csv",
    start_index=0,
):
    results = []
    selected = questions[
        start_index : start_index + max_questions
    ]

    output_path = Path(output_file)

    fields = [
        "task_id",
        "task_type",
        "question",
        "answer",
        "status",
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "tool_calls",
        "tool_call_count",
        "error",
    ]

    file_exists = (
        output_path.exists()
        and output_path.stat().st_size > 0
    )

    mode = "a" if start_index > 0 else "w"

    if start_index > 0 and not file_exists:
        raise FileNotFoundError(
            f"Cannot resume: {output_path} does not exist"
        )

    with output_path.open(
        mode,
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        if mode == "w":
            writer.writeheader()

        for index, task in enumerate(selected, 1):
            print(
                f"\n[{index}/{len(selected)}] "
                f"Running task {task['task_id']}"
            )

            result = run_task(task)
            results.append(result)

            csv_result = result.copy()
            csv_result["tool_calls"] = json.dumps(
                result["tool_calls"]
            )

            writer.writerow(csv_result)
            f.flush()

            print("Status:", result["status"])
            print("Answer:", result["answer"])
            print(
                "Time:",
                result["latency_seconds"],
                "seconds",
            )

    return results
