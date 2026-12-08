import importlib.util
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from course_notebooks.testing import ScriptedChatModel

APP_PATH = Path(__file__).parents[1] / "app.py"
SPEC = importlib.util.spec_from_file_location("task10_cognitive_compass_app", APP_PATH)
assert SPEC is not None and SPEC.loader is not None
APP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APP)


def answers():
    return {key: f"针对 {label} 的情境，我会先检查证据再决定。" for key, label, _ in APP.PROMPTS}


def test_workspace_seeds_skill_and_preserves_existing_profile(tmp_path):
    workspace = APP.prepare_workspace(tmp_path / "workspace")
    profile = workspace / "memory" / "cognitive-profile.md"
    profile.write_text("# 已确认画像\n下次练习概率估计。\n", encoding="utf-8")

    prepared = APP.prepare_workspace(workspace)

    assert prepared == workspace
    assert (workspace / "skills/cognitive-assessment/SKILL.md").is_file()
    assert "概率估计" in profile.read_text(encoding="utf-8")
    assert (workspace / "reports").is_dir()


@pytest.mark.parametrize("run_id", ["../secret", "a/b", "", "space id"])
def test_run_id_rejects_unsafe_paths(run_id):
    with pytest.raises(ValueError):
        APP.validate_run_id(run_id)


def test_answers_require_every_dimension_and_keep_prompt_evidence():
    submission = answers()
    formatted = APP.format_answers(submission)

    assert all(label in formatted for _key, label, _question in APP.PROMPTS)
    assert all(question in formatted for _key, _label, question in APP.PROMPTS)
    submission["systems"] = " "
    with pytest.raises(ValueError, match="每个情境题"):
        APP.format_answers(submission)


def test_profile_writer_rejects_empty_content_and_persists_nonempty_content(tmp_path):
    profile = tmp_path / "memory" / "profile.md"

    with pytest.raises(ValueError, match="不能为空"):
        APP.persist_profile(profile, " \n")

    APP.persist_profile(profile, "# 已确认\n练习寻找反证。  ")
    assert profile.read_text(encoding="utf-8") == "# 已确认\n练习寻找反证。\n"


def test_agent_wires_planning_subagents_skill_files_and_approval(tmp_path):
    workspace = APP.prepare_workspace(tmp_path / "workspace")
    agent = APP.build_agent(
        model=ScriptedChatModel(responses=[AIMessage(content="尚未执行")]),
        workspace=workspace,
    )
    tool_names = set(agent.nodes["tools"].bound.tools_by_name)

    assert {"write_todos", "task", "save_cognitive_profile", "read_file", "write_file"} <= tool_names
    assert (workspace / "skills/cognitive-assessment/SKILL.md").is_file()
    assert agent.get_graph().nodes["__start__"]


def test_profile_is_written_only_after_human_approval(tmp_path):
    workspace = APP.prepare_workspace(tmp_path / "workspace")
    profile = workspace / "memory" / "cognitive-profile.md"
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_cognitive_profile",
                        "args": {"profile_markdown": "# 已确认\n练习寻找反证。"},
                        "id": "save-profile",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="画像已按审批更新。"),
        ]
    )
    agent = APP.build_agent(model=model, workspace=workspace)
    config = {"configurable": {"thread_id": "approval-test"}}

    interrupted = agent.invoke(
        {"messages": [HumanMessage(content="请保存一条画像记忆。")]},
        config=config,
    )

    assert "__interrupt__" in interrupted
    assert profile.read_text(encoding="utf-8") == (
        "# 认知罗盘：已确认的观察\n\n尚无已确认的画像记录。\n"
    )
    agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config)
    assert profile.read_text(encoding="utf-8") == "# 已确认\n练习寻找反证。\n"


def test_rejected_profile_write_leaves_memory_unchanged(tmp_path):
    workspace = APP.prepare_workspace(tmp_path / "workspace")
    profile = workspace / "memory" / "cognitive-profile.md"
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_cognitive_profile",
                        "args": {"profile_markdown": "# 不应保存"},
                        "id": "reject-profile",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="已尊重拒绝，没有更新画像。"),
        ]
    )
    agent = APP.build_agent(model=model, workspace=workspace)
    config = {"configurable": {"thread_id": "rejection-test"}}
    agent.invoke(
        {"messages": [HumanMessage(content="提出保存画像。")]},
        config=config,
    )

    agent.invoke(
        Command(resume={"decisions": [{"type": "reject", "message": "暂不保存"}]}),
        config=config,
    )

    assert profile.read_text(encoding="utf-8") == (
        "# 认知罗盘：已确认的观察\n\n尚无已确认的画像记录。\n"
    )
