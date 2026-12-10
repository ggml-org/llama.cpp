const form = document.getElementById("filters");
const search = document.getElementById("search");
const kind = document.getElementById("kind");
const status = document.getElementById("status");
const timeline = document.getElementById("timeline");
const previous = document.getElementById("previous");
const next = document.getElementById("next");
let page = 1;
let requestId = 0;

function text(tag, value, className) {
    const element = document.createElement(tag);
    element.textContent = value;
    if (className) element.className = className;
    return element;
}

async function load() {
    const currentRequest = ++requestId;
    previous.disabled = true;
    next.disabled = true;
    status.textContent = "Loading local Git history...";
    const params = new URLSearchParams({ page: String(page), kind: kind.value, search: search.value });
    try {
        const response = await fetch(`history?${params}`);
        if (!response.ok) throw new Error(await response.text());
        const data = await response.json();
        if (currentRequest !== requestId) return;
        document.getElementById("commits").textContent = data.commits;
        document.getElementById("tags").textContent = data.tags;
        document.getElementById("matches").textContent = data.total;
        document.getElementById("shallow").hidden = !data.shallow;
        timeline.replaceChildren();
        for (const entry of data.entries) {
            const item = document.createElement("li");
            const heading = document.createElement("div");
            heading.className = "event-heading";
            heading.append(text("span", entry.kind === "tag" ? "TAG" : "COMMIT", `badge ${entry.kind}`));
            const date = new Date(entry.date);
            heading.append(text("time", Number.isNaN(date.valueOf()) ? "Unknown date" : date.toLocaleString()));
            item.append(heading, text("p", entry.title, "title"), text("code", entry.hash.slice(0, 12)));
            timeline.append(item);
        }
        const pages = Math.max(1, Math.ceil(data.total / data.pageSize));
        document.getElementById("page").textContent = `Page ${data.page} of ${pages}`;
        previous.disabled = page <= 1;
        next.disabled = page >= pages;
        status.textContent = data.total ? "" : "No matching events found.";
    } catch (error) {
        if (currentRequest !== requestId) return;
        timeline.replaceChildren();
        status.textContent = `Could not load history: ${error.message}`;
        document.getElementById("page").textContent = "";
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();
    page = 1;
    load();
});
document.getElementById("refresh").addEventListener("click", () => { page = 1; load(); });
previous.addEventListener("click", () => { page--; load(); });
next.addEventListener("click", () => { page++; load(); });
load();
