const cases = {
  tracking: {
    message: "Can you track my order?",
    intent: "track_order",
    confidence: "55.5%",
    note: "Below the 90% threshold. Confirm the intent to review the draft.",
  },
  shipping: {
    message: "What is the shipping cost?",
    intent: "change_shipping_address",
    confidence: "48.6%",
    note: "The classifier doesn’t cover shipping costs. Send this ticket to manual review.",
  },
};

const originalDraft = "To track your order, please contact our support team and provide them with your order number [shop-004].";
const element = (id) => document.getElementById(id);
let activeCase = "tracking";
let step = "intent";

function showStep(next, heading, focus = true) {
  step = next;
  element("intent-review").hidden = next !== "intent";
  element("draft-review").hidden = next !== "draft";
  element("outcome").hidden = next !== "outcome";
  element("review-heading").textContent = heading;
  if (focus) element("review-heading").focus();
}

function selectCase(id, focus = true) {
  activeCase = id;
  const ticket = cases[id];
  for (const key of Object.keys(cases)) element(key).setAttribute("aria-pressed", String(key === id));
  element("ticket").textContent = ticket.message;
  element("intent-label").textContent = ticket.intent;
  element("confidence").textContent = ticket.confidence;
  element("intent-note").textContent = ticket.note;
  element("confirm").hidden = id !== "tracking";
  element("manual").classList.toggle("primary", id === "shipping");
  element("draft").value = originalDraft;
  element("draft").setCustomValidity("");
  element("source").open = false;
  element("saved").hidden = true;
  element("saved-text").textContent = "";
  element("result").textContent = "";
  showStep("intent", "Intent review", focus);
}

function finish(heading, message, reply = "") {
  showStep("outcome", heading);
  element("result").textContent = message;
  element("saved").hidden = !reply;
  element("saved-text").textContent = reply;
}

for (const id of Object.keys(cases)) element(id).addEventListener("click", () => selectCase(id));
element("reset").addEventListener("click", () => selectCase(activeCase));
element("confirm").addEventListener("click", () => {
  if (step === "intent" && activeCase === "tracking") showStep("draft", "Draft review");
});
element("manual").addEventListener("click", () => {
  if (step === "intent") finish("Manual review", "Routed to manual review. No mock update was saved.");
});
element("reject").addEventListener("click", () => {
  if (step === "draft") finish("Draft rejected", "No mock update was saved.");
});
element("draft").addEventListener("input", () => element("draft").setCustomValidity(""));
element("review-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (step !== "draft") return;
  const field = element("draft");
  if (!field.value.trim()) {
    field.setCustomValidity("Enter a reply before approving.");
    field.reportValidity();
    return;
  }
  finish("Reply approved", "One mock update was saved for this demo run.", field.value);
});
selectCase(activeCase, false);
