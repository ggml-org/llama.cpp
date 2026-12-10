import test from "node:test";
import assert from "node:assert/strict";
import { getHistory, parseCommits, parseTags } from "./history.mjs";

test("parses Git records without treating subjects as markup", () => {
    assert.deepEqual(parseCommits("abc\0" + "2026-01-02T00:00:00Z\0<script>x</script>\0"), [
        { kind: "commit", hash: "abc", date: "2026-01-02T00:00:00Z", title: "<script>x</script>" },
    ]);
    assert.deepEqual(parseTags("v1\0" + "2026-01-01T00:00:00Z\0tag-object\0commit-object\n"), [
        { kind: "tag", title: "v1", date: "2026-01-01T00:00:00Z", hash: "commit-object" },
    ]);
    assert.deepEqual(parseTags(""), []);
    assert.throws(() => parseCommits("incomplete"), /Invalid Git commit output/);
    assert.throws(() => parseTags("broken"), /Invalid Git tag output/);
});

test("filters and pages local history and reports shallow checkouts", async () => {
    const tagRecords = Array.from({ length: 60 }, (_, i) => `v${i}\0${"2026-01-01T00:00:00Z"}\0hash${i}\0`).join("\n") + "\n";
    const calls = [];
    const run = async (command, args) => {
        calls.push([command, args]);
        if (args.includes("log")) return { stdout: "abc\0" + "2026-01-02T00:00:00Z\0Fix something\0" };
        if (args.includes("for-each-ref")) return { stdout: tagRecords };
        return { stdout: "true\n" };
    };
    const result = await getHistory("repo", { kind: "tag", page: 2 }, run);
    assert.equal(result.entries.length, 10);
    assert.equal(result.total, 60);
    assert.equal(result.commits, 1);
    assert.equal(result.tags, 60);
    assert.equal(result.shallow, true);
    assert.ok(calls.some(([, args]) => args.includes("-100")));
    const filtered = await getHistory("repo", { search: "FIX" }, run);
    assert.equal(filtered.total, 1);
    assert.equal(filtered.entries[0].title, "Fix something");
});

test("reports Git failures", async () => {
    await assert.rejects(getHistory("repo", {}, async () => { throw new Error("git unavailable"); }), /git unavailable/);
});
