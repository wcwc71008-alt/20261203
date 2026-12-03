"""多 Agent 主从模式

五块内容：
1. 三个工具：计算器、百科知识库、产品资料库
2. 三个子 Agent 子图：数学、写作、百科问答，都必须先查工具再回答
3. 主图 supervisor：只做调度，不干活
4. 检查点：保存每轮状态快照，用 thread_id 隔离会话
5. 演示入口：打印路由、回复、每个线程的历史消息
"""
import ast
import operator as op

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 本地 Ollama 模型，关掉思考模式，回答更快
llm = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    reasoning=False,
)

# 三个子 Agent 回复时用的名字，调度器靠它判断谁干完了活
AGENT_NAMES = {"math_agent", "writer_agent", "qa_agent"}


# ---------- 工具 1：计算器 ----------
# 只允许四则运算和乘方，避免执行任意代码
_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_node(node.operand)
    raise ValueError("不支持的表达式")


@tool
def calculator(expression: str) -> str:
    """计算数学表达式，支持加减乘除、括号和乘方，例如 23*17+45"""
    expr = expression.replace("×", "*").replace("÷", "/")
    try:
        return str(_eval_node(ast.parse(expr, mode="eval")))
    except Exception as e:
        return f"计算失败：{e}"


# ---------- 工具 2：百科知识库 ----------
# 只放少量事实，查不到就让模型说不知道，避免胡编
FACTS = {
    "长江": "长江全长约 6300 公里，是中国第一长河，流经青海、西藏、云南、四川、重庆、"
            "湖北、湖南、江西、安徽、江苏、上海共 11 个省区市，最终注入东海。",
    "珠穆朗玛峰": "珠穆朗玛峰最新测量高程为 8848.86 米，是世界第一高峰。",
}


@tool
def knowledge_lookup(topic: str) -> str:
    """查询本地百科知识库，输入要查的主题词，回答前必须先查"""
    for key, value in FACTS.items():
        if key in topic or topic in key:
            return value
    return "知识库暂未收录该主题，请如实告诉用户不知道，不要编造。"


# ---------- 工具 3：产品资料库 ----------
BRIEFS = {
    "智能台灯": "智能台灯产品事实：搭载 AI 护眼算法，可自动调节色温和亮度；极简设计；"
                "带无线充电底座；支持语音控制；有阅读和观影两种模式。",
}


@tool
def product_brief(product: str) -> str:
    """查询产品资料，写产品文案前必须先查，只能使用查到的事实"""
    for key, value in BRIEFS.items():
        if key in product or product in key:
            return value
    return "资料库没有该产品信息，请只写通用文案，不要编造参数。"


# ---------- 通用：带工具的子 Agent 子图 ----------
def build_agent(tools, name: str, system_prompt: str):
    """工厂函数：生成一个 模型加工具 的循环子图，编译好返回。"""
    llm_auto = llm.bind_tools(tools)                          # 有工具结果后走普通模式
    llm_forced = llm.bind_tools(tools, tool_choice="any")     # 第一轮强制调用工具
    tool_node = ToolNode(tools)

    def used_tool_this_turn(messages) -> bool:
        # 只看本轮用户提问之后的工具消息，避免把上一轮的记录算进来
        for m in reversed(messages):
            if m.type == "human":
                return False
            if m.type == "tool":
                return True
        return False

    def chatbot(state: MessagesState):
        model = llm_auto if used_tool_this_turn(state["messages"]) else llm_forced
        r = model.invoke([SystemMessage(system_prompt)] + state["messages"])
        # 回复带上子 Agent 名字，主图才能识别来源
        return {"messages": [AIMessage(content=r.content, name=name, tool_calls=r.tool_calls)]}

    def route(state: MessagesState):
        # 模型还在要工具就去执行，否则本轮结束
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(MessagesState)
    g.add_node("chatbot", chatbot)
    g.add_node("tools", tool_node)
    g.add_edge(START, "chatbot")
    g.add_conditional_edges("chatbot", route, {"tools": "tools", END: END})
    g.add_edge("tools", "chatbot")      # 工具执行完回到模型总结
    return g.compile()


# ---------- 子图 1：数学子 Agent ----------
math_sub = build_agent(
    [calculator],
    "math_agent",
    "你是一名数学老师。必须先用 calculator 工具算出结果，禁止心算，禁止编造数字；"
    "工具报错就如实说无法计算。最后用一两句话给出答案。",
)

# ---------- 子图 2：写作子 Agent ----------
writer_sub = build_agent(
    [product_brief],
    "writer_agent",
    "你是一名文案策划。必须先调用 product_brief 查产品事实，文案只能使用查到的事实，"
    "禁止编造参数和卖点；资料库没有就写通用文案。120 字以内。",
)

# ---------- 子图 3：百科问答子 Agent ----------
qa_sub = build_agent(
    [knowledge_lookup],
    "qa_agent",
    "你是一名百科助手。必须先调用 knowledge_lookup 查证，只能依据工具返回的内容回答；"
    "查不到就如实说不知道，禁止编造事实。如果问题指代不明（例如只说它），"
    "且上文没有说明对象，就先请用户补充具体对象，禁止猜测。100 字以内。",
)


# ---------- 主图：supervisor 调度器 ----------
class State(MessagesState):
    # 在消息之外加一个字段，记录本轮该派给谁
    route: str


def supervisor(state: State):
    """只做三件事：看上个消息来自谁、决定派给谁、决定是否收工。"""
    last = state["messages"][-1] if state["messages"] else None

    # 最后一条来自子 Agent，说明活干完了，本轮结束
    if last is not None and getattr(last, "name", "") in AGENT_NAMES:
        return {"route": "finish"}

    # 否则让模型判断该派给哪个子 Agent，只输出三个词之一
    question = last.content if last is not None else ""
    sys = SystemMessage(
        "你是任务调度器。判断用户请求该交给哪个子 Agent，只输出下面三个词之一，"
        "不要解释：math（数学计算）、writing（写作、文案）、qa（百科问答）。"
    )
    decision = llm.invoke([sys, HumanMessage(question)]).content.strip().lower()

    for key in ("math", "writing", "qa"):
        if key in decision:
            return {"route": key}

    # 模型没按格式输出时，用关键词兜底，保证路由不会失败
    if any(w in question for w in ("算", "数学", "方程", "等于", "多少", "×", "+", "-")):
        return {"route": "math"}
    if any(w in question for w in ("写", "文案", "作文", "邮件", "宣传")):
        return {"route": "writing"}
    return {"route": "qa"}


# 主图搭建：调度器节点加三个子图节点
builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("math_agent", math_sub)        # 编译好的子图直接当节点挂进来
builder.add_node("writer_agent", writer_sub)
builder.add_node("qa_agent", qa_sub)

builder.add_edge(START, "supervisor")

# 条件边：按 route 字段选子图，finish 就结束
builder.add_conditional_edges(
    "supervisor",
    lambda s: s["route"],
    {
        "math": "math_agent",
        "writing": "writer_agent",
        "qa": "qa_agent",
        "finish": END,
    },
)

# 子 Agent 干完统一回到调度器，由调度器决定收工
builder.add_edge("math_agent", "supervisor")
builder.add_edge("writer_agent", "supervisor")
builder.add_edge("qa_agent", "supervisor")

# 检查点：每轮执行完给 state 打快照，thread_id 不同的会话互相隔离
graph = builder.compile(checkpointer=InMemorySaver())


def show_thread(thread_id: str):
    """打印某线程保存的全部消息，能看到工具调用记录，也能看到会话隔离。"""
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    msgs = state.values.get("messages", [])
    print(f"  [线程 {thread_id}] 共 {len(msgs)} 条消息：")
    for m in msgs:
        # 有名字就显示子 Agent 名；工具消息显示 tool，普通消息显示 human 等
        who = getattr(m, "name", None) or m.type
        text = str(m.content).replace("\n", " ")[:50]
        print(f"    - {who}: {text}")


def run(question: str, thread_id: str):
    """跑一轮对话：打印路由和回复，最后打印该线程累计的消息。"""
    print("-" * 70)
    print(f"用户（线程 {thread_id}）：", question)
    for chunk in graph.stream(
        {"messages": [("user", question)]},
        config={
            "configurable": {"thread_id": thread_id},   # 配了检查点必须带线程号
            "recursion_limit": 12,                      # 防止工具循环停不下来
        },
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            if node == "supervisor":
                print(f"  [{node}] 路由到 {update.get('route')}")
            else:
                msg = update["messages"][-1]
                print(f"  [{node}] 回复：{msg.content}")
    show_thread(thread_id)


if __name__ == "__main__":
    print("图结构（mermaid）：")
    print(graph.get_graph().draw_mermaid())
    print()

    # 同一个线程 user-1 连问三个领域的问题，验证路由、工具和记忆
    run("帮我算一下 23 × 17 + 45 等于多少？", thread_id="user-1")
    run("帮我写一段 80 字左右的智能台灯发布文案。", thread_id="user-1")
    run("长江全长多少公里？流经哪些省份？", thread_id="user-1")

    # 知识库没有的问题，验证模型不胡编
    run("火星上的奥林匹斯山有多高？", thread_id="user-1")

    print("\n" + "-" * 70)
    print("状态隔离演示：同一个问题，分别问 user-1（聊过长江）和 user-2（全新会话）")

    # 同线程能接上上文，知道问的是长江
    run("它流经重庆吗？", thread_id="user-1")

    # 新线程没有历史，模型只能反问是哪条河
    run("它流经重庆吗？", thread_id="user-2")
