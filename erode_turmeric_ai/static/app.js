const form = document.getElementById("chat-form");
if (form) {
  const input = document.getElementById("chat-input");
  const log = document.getElementById("chat-log");
  const button = form.querySelector("button");
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = input.value.trim();
    if (!message) return;
    const user = document.createElement("div");
    user.className = "user";
    user.textContent = message;
    log.appendChild(user);
    input.value = "";
    const pending = document.createElement("div");
    pending.className = "bot";
    pending.textContent = "Thinking…";
    log.appendChild(pending);
    log.scrollTop = log.scrollHeight;
    if (button) button.disabled = true;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      let data = {};
      try {
        data = await response.json();
      } catch {
        data = {};
      }
      pending.textContent =
        data.reply || (response.ok ? "No response." : "Server error. Please try again.");
    } catch {
      pending.textContent = "Could not connect. Please try again.";
    } finally {
      if (button) button.disabled = false;
      log.scrollTop = log.scrollHeight;
    }
  });
}
