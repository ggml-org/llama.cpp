import { createServer } from "node:http";
import { randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { joinSession, createCanvas, CanvasError } from "@microsoft/copilot-sdk/extension";
import manifest from "./extension.json" with { type: "json" };
import { getHistory } from "./history.mjs";

const directory = dirname(fileURLToPath(import.meta.url));
const repository = resolve(directory, "..", "..", "..");
const servers = new Map();
const [declaration] = manifest.canvases;

async function history(input) {
    try {
        return await getHistory(repository, input);
    } catch (error) {
        throw new CanvasError("history_unavailable", `Cannot read local Git history: ${error.message}`);
    }
}

const actionHandlers = {
    get_history: ({ input }) => history(input || {}),
};

async function startServer() {
    const token = randomBytes(24).toString("hex");
    const prefix = `/${token}/`;
    const assets = new Map([
        ["", ["index.html", "text/html; charset=utf-8"]],
        ["canvas.js", ["canvas.js", "text/javascript; charset=utf-8"]],
        ["canvas.css", ["canvas.css", "text/css; charset=utf-8"]],
    ]);

    const server = createServer(async (req, res) => {
        res.setHeader("Cache-Control", "no-store");
        res.setHeader("X-Content-Type-Options", "nosniff");
        res.setHeader("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'");
        const address = server.address();
        if (req.method !== "GET" || !address || req.headers.host !== `127.0.0.1:${address.port}`) {
            res.writeHead(403).end();
            return;
        }
        const url = new URL(req.url, `http://127.0.0.1:${address.port}`);
        if (!url.pathname.startsWith(prefix)) {
            res.writeHead(404).end();
            return;
        }
        const path = url.pathname.slice(prefix.length);
        try {
            if (path === "history") {
                const page = Number(url.searchParams.get("page") || "1");
                const kind = url.searchParams.get("kind") || "all";
                const search = url.searchParams.get("search") || "";
                if (!Number.isSafeInteger(page) || page < 1 || page > 100000 || !["all", "commit", "tag"].includes(kind) || search.length > 200) {
                    res.writeHead(400).end("Invalid history filter");
                    return;
                }
                const data = await history({ page, kind, search });
                res.setHeader("Content-Type", "application/json; charset=utf-8");
                res.end(JSON.stringify(data));
                return;
            }
            const asset = assets.get(path);
            if (!asset) {
                res.writeHead(404).end();
                return;
            }
            const content = await readFile(resolve(directory, asset[0]));
            res.setHeader("Content-Type", asset[1]);
            res.end(content);
        } catch (error) {
            res.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
            res.end(`Unable to load canvas: ${error.message}`);
        }
    });
    await new Promise((resolveListen, reject) => {
        server.once("error", reject);
        server.listen(0, "127.0.0.1", resolveListen);
    });
    return { server, url: `http://127.0.0.1:${server.address().port}${prefix}` };
}

await joinSession({
    canvases: { definitions: [
        createCanvas({
            ...declaration,
            actions: declaration.actions.map((action) => ({ ...action, handler: actionHandlers[action.name] })),
            open: async (ctx) => {
                let entry = servers.get(ctx.instanceId);
                if (!entry) {
                    entry = await startServer();
                    servers.set(ctx.instanceId, entry);
                }
                return { title: "AI Evolution", url: entry.url };
            },
            onClose: async (ctx) => {
                const entry = servers.get(ctx.instanceId);
                if (entry) {
                    servers.delete(ctx.instanceId);
                    await new Promise((resolveClose, reject) => entry.server.close((error) => error ? reject(error) : resolveClose()));
                }
            },
        }),
    ] },
});
