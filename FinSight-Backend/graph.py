"""The agent: a guardrail at the door, then a hand-written ReAct loop with hard caps.

    START -> guardrail --(blocked)--> refusal --> END
                       --(ok)-------> agent --(has tool_calls, under caps)--> tool_executor --> agent ...
                                            --(has tool_calls, cap hit)-----> finalize --> END
                                            --(no tool_calls)---------------> END

The guardrail is a fixed security check. After it, the LLM decides which tools
to call (including ask_user, which pauses the graph) and when to stop; our code
runs the tools and enforces the caps.
"""

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

import cache
from confidence import Assessment, assess
from prompts import (
    ASSET_NAMES,
    FINALIZE_PROMPT,
    GUARDRAIL_PROMPT,
    NEWS_SCORING_PROMPT,
    REFUSALS,
    SCORE_FOOTNOTE,
    SYSTEM_PROMPT,
    WRITER_PROMPT,
)
from resolver import THRESHOLD_ATR

TREND_ATR = 1.0  # a claim also fits if the last 20 bars moved that way by more than one ATR
from state import AgentState, GuardrailDecision, NewsScores
from tools import gather_evidence

log = logging.getLogger("finsight")

# --- Hard caps (all in one place) ---
MAX_QUERY_CHARS = 500      # longer messages are refused before any LLM sees them
MAX_TOOL_ROUNDS = 4        # cap 1: tool rounds per request
DEADLINE_SECONDS = 25      # cap 2: stop gathering evidence after this
MAX_CALLS_PER_ROUND = 6    # cap 4a: extra calls in one round are not run
TOOL_TIMEOUT_SECONDS = 6   # cap 4b: stop waiting for a slow tool
LLM_TIMEOUT_SECONDS = 15   # cap 4c: give up on one slow LLM call (e.g. Groq throttling us)
RECURSION_LIMIT = 2 * MAX_TOOL_ROUNDS + 6  # cap 5: LangGraph's own backstop (should never trigger)
MAX_PAST_TURNS = 3         # earlier turns sent to the LLM (question + answer only)


@tool
def ask_user(question: str) -> str:
    """Ask the trader a short clarifying question and wait for their reply, e.g.
    "Which timeframe: 1H, 4H, 1D or 1W?". Use it only when you can't proceed without the answer."""
    return "ask_user is handled by tool_executor"  # never runs: needs interrupt(), see tool_executor


# gpt-oss on Groq makes a single tool call per turn, so the agent picks a list of
# sources inside gather_evidence instead of calling 7 tools one by one.
TOOLS = [gather_evidence, ask_user]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    model_kwargs={"reasoning_effort": "low"},  # less hidden thinking = fewer tokens
    timeout=LLM_TIMEOUT_SECONDS,
    max_retries=1,
)
# bind_tools attaches the tools' menu cards (JSON schemas) to every request.
agent_llm = llm.bind_tools(TOOLS)
# The writer runs last, after the agent has used most of the minute's 8K-token budget, so a 429
# there usually clears within seconds. More retries (the client waits as Groq's Retry-After says)
# keep the explanation instead of dropping it; evidence gathering is already done by then.
writer_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    model_kwargs={"reasoning_effort": "low"},
    timeout=LLM_TIMEOUT_SECONDS,
    max_retries=3,
)

# The guardrail runs on the small model: cheaper, faster, and its own rate-limit bucket.
guardrail_llm = ChatGroq(
    model="openai/gpt-oss-20b", temperature=0, timeout=LLM_TIMEOUT_SECONDS, max_retries=1,
).with_structured_output(GuardrailDecision)
# Headline scoring also runs on the small model, all headlines in one call.
news_llm = ChatGroq(
    model="openai/gpt-oss-20b", temperature=0, timeout=LLM_TIMEOUT_SECONDS, max_retries=1,
).with_structured_output(NewsScores)

LLM_BUSY = "Sorry, the analysis service is busy right now. Please try again in a minute."


def invoke_structured(llm, messages):
    """Structured output is a forced tool call. gpt-oss-20b now and then misspells the tool's name
    (e.g. 'newsScores' for 'NewsScores') and Groq rejects the reply with a 400 'tool_use_failed'.
    The slip is random (about 1 in 300 calls), so one retry is enough; other errors are raised."""
    try:
        return llm.invoke(messages)
    except Exception as e:
        if "tool_use_failed" not in str(e):
            raise
        log.warning("structured output rejected (%s), retrying once", type(e).__name__)
        return llm.invoke(messages)

# Shared pool: a hung tool keeps its thread, but we never wait for it (no pool shutdown).
_pool = ThreadPoolExecutor(max_workers=MAX_CALLS_PER_ROUND * 2)


def _for_llm(messages: list) -> list:
    """What the LLM is sent: this turn in full, but earlier turns only as question +
    final answer. Old tool calls and results are the bulk of the tokens, and resending
    them every turn pushed us past Groq's free 8K tokens/minute."""
    turn_start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    past = [m for m in messages[:turn_start]
            if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]
    return past[-2 * MAX_PAST_TURNS:] + messages[turn_start:]


def _call_key(call: dict) -> str:
    return f"{call['name']} {json.dumps(call['args'], sort_keys=True)}"


def _cap_reason(state: AgentState) -> str | None:
    """Which cap (if any) stops the loop before running the latest tool_calls."""
    if state.get("tool_rounds", 0) >= MAX_TOOL_ROUNDS:
        return f"max {MAX_TOOL_ROUNDS} tool rounds reached"
    if time.time() - state["started_at"] > DEADLINE_SECONDS:
        return f"{DEADLINE_SECONDS}s deadline reached"
    seen = set(state.get("seen_calls", []))
    if all(_call_key(c) in seen for c in state["messages"][-1].tool_calls):
        return "repeated a tool call it already made"
    return None


def _tool_message(call: dict, output: dict) -> ToolMessage:
    output = json.loads(json.dumps(output, default=str))  # plain JSON values (no numpy), so the checkpointer can save it
    return ToolMessage(
        content=f'<untrusted_data source="{call["name"]}">\n{json.dumps(output)}\n</untrusted_data>',
        name=call["name"],
        tool_call_id=call["id"],
        artifact={"args": call["args"], "output": output},  # raw copy for our code; never sent to the LLM
    )


def _turn_evidence(messages: list) -> tuple[str, str, dict] | None:
    """(symbol, timeframe, {source: result}) gathered this turn, or None if nothing was.
    Repeated gather_evidence calls for the same asset are merged; a new asset starts over."""
    turn_start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    gathered = None
    for m in messages[turn_start:]:
        if not (isinstance(m, ToolMessage) and m.name == "gather_evidence" and m.artifact):
            continue
        args, output = m.artifact["args"], m.artifact["output"]
        if "error" in output:
            continue
        key = (args["symbol"], args["timeframe"])
        if gathered is None or gathered[:2] != key:
            gathered = (*key, {})
        gathered[2].update(output)
    return gathered


def _run_tool(call: dict) -> dict:
    tool = TOOLS_BY_NAME.get(call["name"])
    if tool is None:
        return {"error": f"unknown tool '{call['name']}'"}
    try:
        return tool.invoke(call["args"])
    except Exception as e:  # e.g. ValidationError: DOGE-USD, hours_ahead=500
        return {"error": f"invalid arguments for {call['name']}: {e}"}


def _parse_timeframe(text: str) -> str | None:
    match = re.search(r"\b(1h|4h|1d|1w)\b", text.lower())
    return match.group(1).upper() if match else None


def carry_timeframe(asset: str | None, timeframe: str | None, prev_asset: str | None, prev_timeframe: str | None) -> str | None:
    """The timeframe for this turn. A stated one wins; otherwise the previous one is reused only
    for the same asset ("why?", "again"). A new asset without one ("what's the bias on Ethereum?"
    after BTC 1D) gets None, so the agent asks instead of silently reusing 1D."""
    if timeframe:
        return timeframe
    if asset and prev_asset and asset != prev_asset:
        return None
    return prev_timeframe


def claim_note(claimed_move: str | None, price: dict | None, symbol: str, timeframe: str) -> str | None:
    """One code-written sentence that checks a move the trader stated as fact ("gold is crashing")
    against the price. The claim fits if the last bar moved that way by more than the resolver's
    threshold (0.25 ATR), or the last 20 bars by more than TREND_ATR, unless the other one clearly
    moved the opposite way: then the data is mixed. Never echoes their text."""
    if claimed_move not in ("up", "down"):
        return None
    asset = ASSET_NAMES[symbol]
    said = f"Your message says {asset} is {'rising' if claimed_move == 'up' else 'falling'}."
    if not price or price.get("change_pct_last_bar") is None:
        return f"{said} FinSight couldn't check that: price data is unavailable right now, so treat it as unverified."

    def moved(pct, atrs, direction):  # moved more than `atrs` ATR in that direction
        return (pct is not None and (pct > 0) == (direction == "up")
                and price["last_price"] * abs(pct) / 100 > atrs * price["atr14"])

    other = "down" if claimed_move == "up" else "up"
    pct, pct20 = price["change_pct_last_bar"], price.get("change_pct_20_bars")
    last_for, last_against = moved(pct, THRESHOLD_ATR, claimed_move), moved(pct, THRESHOLD_ATR, other)
    trend_for, trend_against = moved(pct20, TREND_ATR, claimed_move), moved(pct20, TREND_ATR, other)
    change = f"{pct:+.1f}% over the last {timeframe} bar"
    keep = "but the bias below still comes from all the evidence, not from your message."
    if (last_for and trend_against) or (trend_for and last_against):
        return (f"{said} The data is mixed: {asset} moved {change} and {pct20:+.1f}% over the last 20 "
                f"{timeframe} bars, so the bias below comes from all the evidence, not from your message.")
    if last_for:
        return f"{said} That fits the data ({change}), {keep}"
    if trend_for:
        return f"{said} That fits the recent move ({pct20:+.1f}% over the last 20 {timeframe} bars, {change}), {keep}"
    return f"{said} The data doesn't show that: {asset} moved {change}" + (
        f" ({pct20:+.1f}% over 20 bars)." if pct20 is not None else ".")


def _with_note(content: str, note: str | None) -> str:
    """Put the claim check right after the header line, before the explanation."""
    if not note:
        return content
    header, _, rest = content.partition("\n\n")
    return f"{header}\n\n{note}\n\n{rest}" if rest else f"{content}\n\n{note}"


def guardrail(state: AgentState) -> dict:
    """Fixed security check on every new message, before the agent spends any tokens.
    Also starts a fresh turn: the caps' counters reset here."""
    turn = {"tool_rounds": 0, "started_at": time.time(), "seen_calls": [], "stop_reason": None,
            "analysis": None, "cache_hit": None, "follow_up": False, "claimed_move": None}
    query = state["messages"][-1].content
    if len(query) > MAX_QUERY_CHARS:
        return {**turn, "guardrail_result": "too_long"}
    prompt = GUARDRAIL_PROMPT.format(asset=state.get("asset"), timeframe=state.get("timeframe"))
    try:
        decision = invoke_structured(guardrail_llm, [SystemMessage(prompt), HumanMessage(query)])
    except Exception as e:  # fail closed: if we can't check it, we don't run it
        log.error("guardrail LLM call failed, request refused: %s", e)
        return {**turn, "guardrail_result": "error"}
    asset = decision.asset or state.get("asset")
    timeframe = carry_timeframe(decision.asset, decision.timeframe, state.get("asset"), state.get("timeframe"))
    fresh_request = decision.category == "ok" and decision.new_analysis and asset and timeframe
    # "why?" after an answer: explain that answer. Live tests caught the agent re-gathering
    # evidence for it (a new score, ~4K tokens), so on these turns it gets no tools at all.
    follow_up = not decision.new_analysis and any(isinstance(m, AIMessage) for m in state["messages"])
    return {**turn, "guardrail_result": decision.category, "asset": asset, "timeframe": timeframe,
            "cache_hit": cache.get(asset, timeframe) if fresh_request else None, "follow_up": follow_up,
            "claimed_move": decision.claimed_move}


def serve_cached(state: AgentState) -> dict:
    """Same asset + timeframe answered recently: reuse it (0 tokens, consistent answer)."""
    hit, a = state["cache_hit"], state["cache_hit"]["analysis"]
    note = claim_note(state.get("claimed_move"), a.get("price"), a["asset"], a["timeframe"])
    return {"messages": [AIMessage(content=_with_note(hit["content"], note))], "analysis": a}


def refusal(state: AgentState) -> dict:
    """A fixed message per category. Never echoes the user's text back."""
    return {"messages": [AIMessage(content=REFUSALS[state["guardrail_result"]])]}


def agent(state: AgentState) -> dict:
    """Ask the LLM what to do next. It returns either tool_calls (a request) or an answer."""
    rounds_left = MAX_TOOL_ROUNDS - state.get("tool_rounds", 0)
    timeframe = state.get("timeframe")
    context = (
        f"\nAsset: {state.get('asset') or 'unknown'}. "
        + (f"Timeframe: {timeframe} (use it unless the trader asks for a different one)."
           if timeframe else "Timeframe: unknown.")
        + f"\nTool rounds left: {rounds_left}. Request everything you still need in this turn."
    )
    model = agent_llm
    if state.get("follow_up"):
        model = llm  # no tools bound: it can only answer from the conversation
        context += "\nThe trader is asking about your previous answer: explain it from the conversation (no READY)."
    try:
        response = model.invoke([SystemMessage(SYSTEM_PROMPT + context)] + _for_llm(state["messages"]))
    except Exception as e:  # timeout / rate limit / provider down: answer politely, don't crash
        log.error("agent LLM call failed, answered busy: %s", e)
        return {"messages": [AIMessage(content=LLM_BUSY)], "stop_reason": f"LLM unavailable ({type(e).__name__})"}
    return {"messages": [response]}


def tool_executor(state: AgentState) -> dict:
    """Run the requested tools in parallel; answer EVERY tool_call with one ToolMessage."""
    calls = state["messages"][-1].tool_calls
    seen = set(state.get("seen_calls", []))
    update = {}

    outputs, futures = {}, {}
    # ask_user first: interrupt() pauses the whole graph here. When the trader replies,
    # LangGraph re-runs this node from the top and interrupt() returns their answer.
    for call in calls:
        if call["name"] == "ask_user":
            answer = str(interrupt({"question": call["args"].get("question", "")}))[:MAX_QUERY_CHARS]
            answer = answer.strip() or "(no answer)"
            outputs[call["id"]] = {"trader_replied": answer}
            update["started_at"] = time.time()  # waiting for the human doesn't count against the deadline
            if timeframe := _parse_timeframe(answer):
                update["timeframe"] = timeframe

    for i, call in enumerate(c for c in calls if c["name"] != "ask_user"):
        if i >= MAX_CALLS_PER_ROUND:
            outputs[call["id"]] = {"error": f"not run: max {MAX_CALLS_PER_ROUND} tool calls per round"}
        elif _call_key(call) in seen:
            outputs[call["id"]] = {"error": "not run: you already made this exact call, see its earlier result"}
        else:
            futures[call["id"]] = _pool.submit(_run_tool, call)

    wait(futures.values(), timeout=TOOL_TIMEOUT_SECONDS)  # all run at once; total wait <= 6s
    for call_id, future in futures.items():
        outputs[call_id] = future.result() if future.done() else {"error": f"timed out after {TOOL_TIMEOUT_SECONDS}s"}

    return {
        **update,
        # same order as requested; every tool_call id gets exactly one ToolMessage
        "messages": [_tool_message(c, outputs[c["id"]]) for c in calls],
        "tool_rounds": state.get("tool_rounds", 0) + 1,
        "seen_calls": list(seen | {_call_key(c) for c in calls}),
    }


def score_news(news: dict | None, symbol: str, timeframe: str) -> list[dict] | None:
    """One small-model call scores all headlines at once. None = news counts as missing."""
    if not news or "error" in news or not news.get("articles"):
        return None
    lines = [f"{i}. {a['title']}" + (f" - {a['snippet']}" if a.get("snippet") else "")
             for i, a in enumerate(news["articles"])]
    prompt = NEWS_SCORING_PROMPT.format(asset=ASSET_NAMES[symbol], timeframe=timeframe)
    data = '<untrusted_data source="news">\n' + "\n".join(lines) + "\n</untrusted_data>"
    try:
        result = invoke_structured(news_llm, [SystemMessage(prompt), HumanMessage(data)])
    except Exception as e:
        log.error("news scoring failed, news counted as missing: %s", e)
        return None
    valid = {s.index: s for s in result.scores if 0 <= s.index < len(lines)}
    return [{"direction": s.direction, "relevance": s.relevance} for s in valid.values()]


def _compact(results: dict) -> dict:
    """The evidence the writer sees: headlines only for news."""
    compact = dict(results)
    if "news" in compact and "articles" in compact["news"]:
        compact["news"] = [a["title"] for a in compact["news"]["articles"]]
    return compact


def _write_answer(assessment: Assessment, symbol: str, timeframe: str, results: dict) -> AIMessage:
    """Header and breakdown come from code; only the explanation in between is LLM-written."""
    asset = ASSET_NAMES[symbol]
    prompt = WRITER_PROMPT.format(asset=asset, timeframe=timeframe, bias=assessment.bias,
                                  score=assessment.score, bucket=assessment.bucket,
                                  breakdown="\n".join(f"- {line}" for line in assessment.breakdown))
    data = f'<untrusted_data source="evidence">\n{json.dumps(_compact(results), default=str)}\n</untrusted_data>'
    try:
        response = writer_llm.invoke([SystemMessage(prompt), HumanMessage(data)])
        explanation, usage = response.content.strip(), response.usage_metadata
    except Exception as e:
        log.error("writer LLM call failed, answer sent without explanation: %s", e)
        explanation, usage = "(Explanation unavailable right now; the bias and score were computed from the evidence below.)", None

    content = (
        f"{asset} {timeframe} - Bias: {assessment.bias} | Evidence score {assessment.score}/100 ({assessment.bucket})"
        f"\n\n{explanation}\n\nHow the score was built:\n"
        + "\n".join(f"- {line}" for line in assessment.breakdown)
        + f"\n\n{SCORE_FOOTNOTE}"
    )
    return AIMessage(content=content, usage_metadata=usage)


def finalize(state: AgentState) -> dict:
    """Turn this turn's evidence into the final answer. Runs when the agent says READY,
    or when a cap stops the loop. The bias and score come from confidence.py; the LLM
    only writes the explanation around them."""
    last = state["messages"][-1]
    reason = _cap_reason(state) if last.tool_calls else None
    skipped = [_tool_message(c, {"error": f"not run: {reason}"}) for c in last.tool_calls]
    update = {"stop_reason": reason} if reason else {}

    gathered = _turn_evidence(state["messages"])
    if gathered is None:  # a cap hit before any evidence came back: answer from what we have
        prompt = [SystemMessage(SYSTEM_PROMPT)] + _for_llm(state["messages"]) + skipped
        try:
            response = llm.invoke(prompt + [SystemMessage(FINALIZE_PROMPT.format(reason=reason))])
        except Exception:
            response = AIMessage(content=LLM_BUSY)
        return {**update, "messages": skipped + [response]}

    symbol, timeframe, results = gathered
    assessment, analysis = analyse(results, symbol, timeframe)
    answer = _write_answer(assessment, symbol, timeframe, results)
    if not last.tool_calls:
        answer.id = last.id  # same id: replaces the agent's "READY" message instead of adding one
    cache.put(symbol, timeframe, {"content": answer.content, "analysis": analysis})  # cached without the claim note
    answer.content = _with_note(answer.content, claim_note(state.get("claimed_move"), analysis["price"], symbol, timeframe))
    return {**update, "messages": skipped + [answer], "analysis": analysis}


def analyse(results: dict, symbol: str, timeframe: str) -> tuple[Assessment, dict]:
    """Evidence in, bias + score out (no writer). Shared by finalize and the collector,
    so the scheduled forward test grades exactly the engine the trader sees."""
    assessment = assess(results, symbol, timeframe, score_news(results.get("news"), symbol, timeframe))
    pa = results.get("price_action") or {}
    analysis = {
        "asset": symbol, "timeframe": timeframe, **assessment.model_dump(),
        # what Stage 7 grades against: where price was, and how big a typical move is
        "price": {k: pa.get(k) for k in ("last_price", "atr14", "trend", "change_pct_last_bar", "change_pct_20_bars")} if pa and "error" not in pa else None,
    }
    return assessment, analysis


def after_guardrail(state: AgentState) -> Literal["agent", "refusal", "serve_cached"]:
    if state["guardrail_result"] != "ok":
        return "refusal"
    return "serve_cached" if state.get("cache_hit") else "agent"


def should_continue(state: AgentState) -> Literal["tool_executor", "finalize", "__end__"]:
    """tool_calls: run them, unless a cap says stop. No tool_calls: the LLM is done, so
    score the evidence (finalize), or end if it just answered from the conversation."""
    if state["messages"][-1].tool_calls:
        return "finalize" if _cap_reason(state) else "tool_executor"
    return "finalize" if _turn_evidence(state["messages"]) else END


def make_checkpointer():
    """Where conversations live. With DATABASE_URL set: Postgres, so chats and paused
    questions survive a restart. Otherwise (tests, no database): in process memory.
    If Postgres can't be reached, fall back to memory rather than refuse to start."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        return MemorySaver()
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        # autocommit + dict rows + no prepared statements: what PostgresSaver expects
        pool = ConnectionPool(url, min_size=1, max_size=10, timeout=5, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(pool)
        saver.setup()  # creates its tables on first run
        return saver
    except Exception:
        log.exception("Postgres conversation storage unavailable; using in-memory storage")
        return MemorySaver()


def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    graph.add_node("guardrail", guardrail)
    graph.add_node("refusal", refusal)
    graph.add_node("serve_cached", serve_cached)
    graph.add_node("agent", agent)
    graph.add_node("tool_executor", tool_executor)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", after_guardrail)
    graph.add_edge("refusal", END)
    graph.add_edge("serve_cached", END)
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tool_executor", "agent")
    graph.add_edge("finalize", END)
    # The checkpointer saves state after every step, per thread_id. interrupt() needs it
    # (to resume where it paused) and it gives follow-up questions their memory.
    return graph.compile(checkpointer=checkpointer or make_checkpointer()).with_config(recursion_limit=RECURSION_LIMIT)


agent_graph = build_graph()
CONVERSATION_STORAGE = "memory" if isinstance(agent_graph.checkpointer, MemorySaver) else "postgres"
