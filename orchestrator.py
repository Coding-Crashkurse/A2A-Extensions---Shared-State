"""Orchestrator Agent - routes to sub-agents with shared chat history."""

import json
import logging
from pathlib import Path
from typing import Literal

import httpx
import uvicorn
from a2a.client import ClientConfig, create_text_message_object
from a2a.client.card_resolver import A2ACardResolver
from a2a.client.client_factory import ClientFactory
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2ARESTFastAPIApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentSkill,
    TransportProtocol,
)
from a2a.utils import get_message_text, new_agent_text_message, new_task
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from history_client import HistoryClient
from shared_history_ext import SHARED_HISTORY_EXTENSION_URI

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("Orchestrator")

BASE_URL = "http://localhost:8001"
FOOTBALL_AGENT_URL = "http://localhost:8002"
GENERAL_AGENT_URL = "http://localhost:8003"
AGENT_NAME = "Orchestrator Agent"

ROUTER_MODEL = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, max_tokens=250, timeout=30)
FINALIZER_MODEL = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, max_tokens=650, timeout=30)


class RouteDecision(BaseModel):
    target: Literal["football", "general"] = Field(
        description="Pick 'football' only if the message is primarily about soccer/football."
    )
    query: str = Field(description="Short explicit query to send to the chosen agent.")
    reason: str = Field(description="Short internal reason for debugging.")


class FinalAnswer(BaseModel):
    answer: str = Field(
        description="Final user-facing answer. Must mention which agent was consulted."
    )


class OrchestratorExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        timeout = httpx.Timeout(60.0, connect=10.0)

        chat_id = None
        if context.message.metadata:
            chat_id = context.message.metadata.get("chatId")

        user_text = context.get_user_input()
        log.info("incoming request  text=%s  chat_id=%s", user_text[:80], chat_id)
        history_block = "(no prior conversation)"

        if chat_id:
            async with HistoryClient() as hc:
                history = await hc.get(chat_id, last=20)
                if history:
                    log.info("loaded history  chat_id=%s  messages=%d", chat_id, len(history))
                else:
                    log.info("no history found  chat_id=%s", chat_id)
                history_block = hc.format_for_llm(history)
                await hc.append(chat_id, role="user", content=user_text)
        else:
            log.info("no chat_id in metadata, skipping history")

        async with httpx.AsyncClient(timeout=timeout) as http:
            football_card = await A2ACardResolver(http, FOOTBALL_AGENT_URL).get_agent_card()
            general_card = await A2ACardResolver(http, GENERAL_AGENT_URL).get_agent_card()

            football_card_json = json.dumps(
                football_card.model_dump(exclude_none=True), ensure_ascii=False, indent=2
            )
            general_card_json = json.dumps(
                general_card.model_dump(exclude_none=True), ensure_ascii=False, indent=2
            )

            football_client = ClientFactory(
                ClientConfig(
                    httpx_client=http,
                    supported_transports=[TransportProtocol.http_json],
                    streaming=True,
                    polling=False,
                )
            ).create(football_card)

            general_client = ClientFactory(
                ClientConfig(
                    httpx_client=http,
                    supported_transports=[TransportProtocol.http_json],
                    streaming=False,
                    polling=False,
                )
            ).create(general_card)

            try:
                router = create_agent(
                    model=ROUTER_MODEL,
                    tools=[],
                    response_format=RouteDecision,
                    system_prompt=(
                        "You are an orchestrator.\n"
                        "CRITICAL: Do NOT answer the user's question yourself.\n"
                        "Select exactly ONE remote agent and produce a short query.\n\n"
                        "Routing rules:\n"
                        "- target='football' only if about soccer.\n"
                        "- otherwise target='general'.\n\n"
                        "Use the conversation history to understand context.\n\n"
                        "=== CONVERSATION HISTORY ===\n"
                        f"{history_block}\n"
                        "=== END HISTORY ===\n\n"
                        f"FOOTBALL_AGENT_CARD:\n{football_card_json}\n\n"
                        f"GENERAL_AGENT_CARD:\n{general_card_json}\n"
                    ),
                )

                router_result = await router.ainvoke(
                    {"messages": [HumanMessage(content=user_text)]}
                )
                decision: RouteDecision = router_result["structured_response"]
                log.info("routed to=%s  reason=%s", decision.target, decision.reason)

                used_card = football_card if decision.target == "football" else general_card
                used_client = football_client if decision.target == "football" else general_client

                outbound = create_text_message_object(content=decision.query)
                if chat_id:
                    outbound.metadata = {"chatId": chat_id}

                events = used_client.send_message(outbound)
                remote_task, _ = await anext(events)
                async for remote_task, _ in events:  # noqa: B007
                    pass

                remote_text = get_message_text(remote_task.status.message)

                finalizer = create_agent(
                    model=FINALIZER_MODEL,
                    tools=[],
                    response_format=FinalAnswer,
                    system_prompt=(
                        "You are the final formatting step.\n"
                        "ONLY use the REMOTE_AGENT_ANSWER. Do NOT add your own facts.\n"
                        'Start with: I consulted agent "<NAME>" and received:\n'
                    ),
                )

                finalizer_input = (
                    f'AGENT_USED: "{used_card.name}" ({used_card.url})\n'
                    f"REMOTE_AGENT_ANSWER:\n{remote_text}\n"
                )

                finalizer_result = await finalizer.ainvoke(
                    {"messages": [HumanMessage(content=finalizer_input)]}
                )
                final: FinalAnswer = finalizer_result["structured_response"]

                if chat_id:
                    async with HistoryClient() as hc:
                        await hc.append(
                            chat_id,
                            role="agent",
                            content=final.answer,
                            agent_name=f"{AGENT_NAME} → {used_card.name}",
                        )

                task = new_task(context.message)
                await event_queue.enqueue_event(task)

                updater = TaskUpdater(event_queue, task.id, task.context_id)
                await updater.complete(
                    new_agent_text_message(
                        final.answer, context_id=task.context_id, task_id=task.id
                    )
                )

                log.info(
                    "completed task_id=%s chat_id=%s routed=%s reason=%s",
                    task.id,
                    chat_id,
                    decision.target,
                    decision.reason,
                )

            finally:
                await football_client.close()
                await general_client.close()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        return


agent_card = AgentCard(
    name=AGENT_NAME,
    description=(
        "Orchestrator agent with shared chat history. "
        "Routes to sub-agents, forwards chatId for history continuity."
    ),
    url=BASE_URL,
    version="0.2.0",
    protocol_version="0.3.0",
    preferred_transport=TransportProtocol.http_json,
    capabilities=AgentCapabilities(
        streaming=False,
        push_notifications=False,
        extensions=[
            AgentExtension(
                uri=SHARED_HISTORY_EXTENSION_URI,
                description=(
                    "Shared conversation history. Pass chatId in message metadata. "
                    "The orchestrator and all sub-agents read/write to the same store."
                ),
                required=False,
            )
        ],
    ),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    skills=[
        AgentSkill(
            id="orchestrator.route_and_delegate",
            name="Route + Delegate (with Shared History)",
            description=(
                "Selects a sub-agent, delegates, returns result with attribution. "
                "Supports chatId in metadata for persistent cross-agent conversation history."
            ),
            tags=["orchestrator", "routing", "delegation", "a2a", "history"],
            examples=["Explain the offside rule briefly.", "What did we talk about last time?"],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
        )
    ],
)

handler = DefaultRequestHandler(
    agent_executor=OrchestratorExecutor(),
    task_store=InMemoryTaskStore(),
)

app = A2ARESTFastAPIApplication(agent_card=agent_card, http_handler=handler).build()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
