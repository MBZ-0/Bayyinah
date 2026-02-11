const askButton = document.getElementById("askButton");
const questionInput = document.getElementById("question");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const answerTextEl = document.getElementById("answerText");
const refusalTextEl = document.getElementById("refusalText");
const disclaimerTextEl = document.getElementById("disclaimerText");
const modeSelectEl = document.getElementById("modeSelect");
const debugToggleEl = document.getElementById("debugToggle");
const citationsSectionEl = document.getElementById("citationsSection");
const citationsListEl = document.getElementById("citationsList");
const debugSectionEl = document.getElementById("debugSection");
const debugTextEl = document.getElementById("debugText");

askButton.addEventListener("click", async () => {
  const question = questionInput.value.trim();
  if (!question) {
    statusEl.textContent = "Enter a question first.";
    return;
  }

  askButton.disabled = true;
  statusEl.textContent = "Searching Qur'an verses and grounding response...";
  resultEl.classList.add("hidden");
  citationsSectionEl.classList.add("hidden");
  debugSectionEl.classList.add("hidden");

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        mode: modeSelectEl.value,
        debug: Boolean(debugToggleEl.checked),
      }),
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Request failed.");
    }

    const payload = await response.json();
    answerTextEl.textContent = payload.answer;
    refusalTextEl.textContent = payload.refusal_reason || "";
    const limits = Array.isArray(payload.limitations) ? payload.limitations.join(" | ") : "";
    disclaimerTextEl.textContent = [payload.disclaimer || "", limits].filter(Boolean).join(" ");

    citationsListEl.innerHTML = "";
    if (Array.isArray(payload.citations) && payload.citations.length > 0) {
      for (const c of payload.citations) {
        const item = document.createElement("article");
        item.className = "citation-item";
        item.innerHTML = `
          <p class="citation-ref">${c.reference} - ${c.surah_name_en} (${c.surah_name_ar})</p>
          <p>${c.excerpt}</p>
          <p class="citation-arabic">${c.arabic}</p>
          <p><strong>English:</strong> ${c.english}</p>
        `;
        citationsListEl.appendChild(item);
      }
      citationsSectionEl.classList.remove("hidden");
    }

    resultEl.classList.remove("hidden");
    if (payload.debug) {
      debugTextEl.textContent = JSON.stringify(payload.debug, null, 2);
      debugSectionEl.classList.remove("hidden");
    }
    statusEl.textContent = payload.grounded
      ? "Grounded response returned."
      : "Refused due to weak grounding.";
  } catch (err) {
    statusEl.textContent = err.message || "Unexpected error.";
  } finally {
    askButton.disabled = false;
  }
});
