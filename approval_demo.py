from typing import TypedDict, NotRequired

from loading import classify_ticket
from retrieval import retrieve_articles, draft_reply

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langchain_core.runnables import RunnableConfig

class TicketState(TypedDict):
    draft: NotRequired[str | None]
    approved: NotRequired[bool]
    message: str
    intent: NotRequired[str]
    confidence: NotRequired[float]
    status: NotRequired[str]
    citation_ids: NotRequired[list[str]]
    supporting_passages: NotRequired[list[dict]]

def review_draft(state):
    review = interrupt(state["draft"])
    return {
        "approved": review["approved"],
        "draft": review["draft"],
    }

def create_draft(state):
    articles = retrieve_articles(state["message"])
    return draft_reply(state["message"], articles)

def review_intent(state):
    confirmed_intent = interrupt({
        "suggested_intent": state["intent"],
        "confidence": state["confidence"],
    })
    return {"intent": confirmed_intent}

def route_reviewed_intent(state):
    if state["intent"] == "human_review":
        return END
    return "create_draft"

def classify(state):
    return classify_ticket(state["message"])

def route_intent(state):
    if state["confidence"] <= 0.90:
        return "review_intent"
    return "create_draft"

def route_draft(state):
    if state["status"] == "insufficient_information":
        return END
    return "review_draft"

builder = StateGraph(TicketState)

builder.add_node("classify", classify)
builder.add_node("review_intent", review_intent)
builder.add_node("review_draft", review_draft)
builder.add_node("create_draft", create_draft)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_intent)
builder.add_conditional_edges("review_intent", route_reviewed_intent)
builder.add_conditional_edges("create_draft", route_draft)
builder.add_edge("review_draft", END)

config: RunnableConfig = {"configurable": {"thread_id": "ticket-014"}}

with SqliteSaver.from_conn_string("checkpoints.sqlite") as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)

    snapshot = graph.get_state(config)
    if not snapshot.values:
        result = graph.invoke(
            {"message": "Can you track my order?"},
            config=config,
        )
        print(result)

    elif snapshot.next:
        if "review_intent" in snapshot.next:
            print("Suggested intent:", snapshot.values["intent"])
            print("Confidence:", snapshot.values["confidence"])

            confirmed_intent = input("Enter the confirmed intent, or human_review: ").strip()            
            result = graph.invoke(
                Command(resume=confirmed_intent),
                config=config,
            )
            print(result)

        else:
            print("Draft:", snapshot.values["draft"])
            print("Supporting passages:")
            for article in snapshot.values.get("supporting_passages", []):
                print(f"[{article['id']}] {article['title']}: {article['text']}")
            answer = input("Approve, edit, or reject? ").strip().lower()

            while answer not in ("approve", "edit", "reject"):
                print("Please enter approve, edit, or reject.")
                answer = input("Approve, edit, or reject? ").strip().lower()

            if answer == "edit":
                draft = input("Enter the edited draft: ")
                approved = True
            elif answer == "approve":
                draft = snapshot.values["draft"]
                approved = True
            else:
                draft = snapshot.values["draft"]
                approved = False

            review = {"approved": approved, "draft": draft}
            result = graph.invoke(Command(resume=review), config=config)
            print(result)

    else:
        if snapshot.values.get("status") == "insufficient_information":
            print("Manual review needed: the articles don't answer this question.")
        elif snapshot.values.get("intent") == "human_review":
            print("Manual review needed: unsupported intent.")
        else:
            print("Ticket has already been reviewed")
