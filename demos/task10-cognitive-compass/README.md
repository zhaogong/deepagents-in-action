# Task 10：认知罗盘——探索性认知画像 Agent

「认知罗盘」用四道开放式情境题，引导用户展示自己在**证据与来源、概率与不确定性、系统与因果、反思与信念更新**方面的推理过程。它以回答中的具体证据做形成性反馈，标注局部等级、可能盲点和置信度，再给出练习建议。

## 重要的测量边界

本项目**不提供全球排名、百分位、IQ 或心理/临床诊断**。四道项目自编情境题不是经过代表性人群验证的量表；没有可靠常模就不能推断一个人处于“世界整体人群”的什么位置。报告中的 1–4 级只描述单次回答与该维度 rubric 的匹配程度，不代表稳定能力，也不能跨人比较或相加为总分。

“证据不足”不等于能力低。回答太短或缺少上下文时，Agent 应标为证据不足并降低置信度。结果适合作为自我反思与练习起点，不应被用于招聘、诊断、教育分流或其他高影响决策。

## 课程能力综合

| 课程能力 | 项目中的实际用法 |
| --- | --- |
| 任务规划 | `TodoListMiddleware` 规划读取画像、分维度评阅、报告和记忆确认。 |
| 子 Agent | 四个专门评阅 Agent 分别分析四种推理维度，主 Agent 汇总并保留证据边界。 |
| 文件系统 | `FilesystemBackend` 在本机工作区读取 Skill、写入 Markdown 报告和画像。 |
| Skills | `cognitive-assessment` Skill 定义量表边界、局部 rubric 和报告结构。 |
| 长期记忆 | 将本人确认的练习方向保存在本机画像文件中，供后续反思参考。 |
| 人工审批（HITL） | `save_cognitive_profile` 写入前暂停；用户可批准、编辑或拒绝。 |

## 环境和运行

需要 Python 3.12、uv 和支持工具调用的模型。复用仓库 `notebooks/` 中的锁定依赖，不新增依赖。

在仓库根目录安装环境：

```bash
uv sync --project notebooks --locked
```

配置根目录未提交的 `.env`，示例：

```dotenv
SILICONFLOW_API_KEY=your-key
MODEL_NAME=your-tool-calling-model
```

也支持 `MODEL_API_KEY`、`MODEL_BASE_URL` 和 `MODEL_NAME` 通用配置。详见[课程 README 模型说明](../../notebooks/README.md#live-records)。请勿提交真实密钥。

启动交互式评估：

```bash
uv run --project notebooks --locked python demos/task10-cognitive-compass/app.py --run-id demo
```

默认数据保存在 `~/.deepagents-course/task10/`。可以用 `--data-dir /path/to/private-data` 指定工作区。测评 ID 仅接受字母、数字、下划线和连字符。模型调用会将回答和必要的历史画像发送到所配置的模型服务，并可能产生费用；没有有效配置时程序会报错，不会切换成假结果。

## 现场演示脚本（约 4 分钟）

1. 展示 `skills/cognitive-assessment/SKILL.md` 中的测量边界，以及 `app.py` 中四个评阅子 Agent；说明这不是人群排名器。
2. 运行上面的命令，用虚构情境回答演示。例如，针对“30% 降雨概率”：

   > 我会看活动是否能延期、室内备选的成本和现场人数。若室内预案成本很低，我会先准备；若很高，我会再看预报更新时间和临近时的降雨概率，不把 30% 当成一定下雨。

3. 展示四个维度的委派评阅和 Markdown 报告，检查每个结论是否能指回具体回答、是否区分“观察”与“推测”、证据不足时置信度是否降低。
4. Agent 提出记忆草稿后选择 `n`，确认 `memory/cognitive-profile.md` 未变化；再运行一次并选择 `y`，展示等待人工审批的工具请求和获批后的本机档案。
5. 邀请观众反馈：哪条结论证据最充分？哪条可能过度推断？练习建议是否可执行？哪些题目或维度需要改进？

截图/录屏可展示终端情境回答、委派摘要、报告和审批过程。请使用虚构回答，隐藏 Key 和个人档案。仓库不包含伪造结果截图；按上述步骤现场运行并录制真实结果。

## 本机数据与局限

- 默认文件位于 `~/.deepagents-course/task10/`：报告在 `reports/`，本人确认的画像在 `memory/cognitive-profile.md`，流程规范副本在 `skills/`。
- 报告是模型生成的反思材料，可能出错；请以原始回答为准并自行核对。
- Checkpointer 使用内存，程序退出后不恢复对话；报告和批准保存的画像仍保留在本机。
- 不要输入密码、API Key 或无关敏感个人信息。拒绝记忆审批不会执行画像写入。

## 测试

```bash
uv run --project notebooks --locked pytest demos/task10-cognitive-compass/tests -q
```
