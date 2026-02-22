"""General-purpose Agent - with shared chat history."""

import logging
from pathlib import Path

import uvicorn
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
from a2a.utils import new_agent_text_message, new_task
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from history_client import HistoryClient
from shared_history_ext import SHARED_HISTORY_EXTENSION_URI

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("GeneralAgent")

BASE_URL = "http://localhost:8003"
AGENT_NAME = "General Message Agent"

MODEL = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, max_tokens=650, timeout=30)


class GeneralMessageExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        user_text = context.get_user_input()
        log.info("incoming request  text=%s", user_text[:80])

        chat_id = None
        if context.message.metadata:
            chat_id = context.message.metadata.get("chatId")

        history_block = "(no prior conversation)"

        if chat_id:
            async with HistoryClient() as hc:
                history = await hc.get(chat_id, last=30)
                if history:
                    log.info("loaded history  chat_id=%s  messages=%d", chat_id, len(history))
                else:
                    log.info("no history found  chat_id=%s", chat_id)
                history_block = hc.format_for_llm(history)
                await hc.append(chat_id, role="user", content=user_text)
        else:
            log.info("no chat_id in metadata, skipping history")

        agent = create_agent(
            model=MODEL,
            tools=[],
            system_prompt=(
                "You are a general assistant.\n"
                "Answer in English. Be concise and practical.\n\n"
                "=== CONVERSATION HISTORY ===\n"
                f"{history_block}\n"
                "=== END HISTORY ==="
            ),
        )

        result = await agent.ainvoke({"messages": [HumanMessage(content=user_text)]})
        answer = result["messages"][-1].content

        if chat_id:
            async with HistoryClient() as hc:
                await hc.append(chat_id, role="agent", content=answer, agent_name=AGENT_NAME)

        task = new_task(context.message)
        await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.complete(
            new_agent_text_message(answer, context_id=task.context_id, task_id=task.id)
        )
        log.info("completed task_id=%s chat_id=%s", task.id, chat_id)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        return


agent_card = AgentCard(
    name=AGENT_NAME,
    description="General-purpose agent with shared chat history support.",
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
                    "Reads/writes conversation history from shared store. Pass chatId in metadata."
                ),
                required=False,
            )
        ],
    ),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    skills=[
        AgentSkill(
            id="general.chat",
            name="General Q&A (with History)",
            description=(
                "Answers general questions."
                " Supports chatId in metadata for persistent conversation history."
            ),
            tags=["general", "chat", "llm", "history"],
            examples=["Explain JSON-RPC briefly."],
            input_modes=["text/plain"],
            output_modes=["text/plain"],
        )
    ],
)

handler = DefaultRequestHandler(
    agent_executor=GeneralMessageExecutor(),
    task_store=InMemoryTaskStore(),
)

app = A2ARESTFastAPIApplication(agent_card=agent_card, http_handler=handler).build()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8003)
