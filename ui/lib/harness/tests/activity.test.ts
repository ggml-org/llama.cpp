import { describe, expect, it } from "vitest";
import {
  createTracePhraser,
  emptyToolActivity,
  formatToolActivity,
  isToolActivityEmpty,
  mergeToolActivity,
  TOOL_ACTIVITY_MAX_COMMANDS,
  TOOL_ACTIVITY_MAX_LISTED,
  ToolCallSummaryKind,
  type ToolActivity,
} from "../src/index.js";

// an app's tool that loads others, phrased as loading tools: it only makes them callable
const LOAD_TOOLS = "load_tools";
const { collectToolActivity } = createTracePhraser({
  phrasings: {
    [LOAD_TOOLS]: { object: "tools", past: "Loaded", present: "Loading", summary: ToolCallSummaryKind.LOAD_TOOLS },
  },
});
const call = (name: string, args: object) => ({ arguments: JSON.stringify(args), name });

describe("collectToolActivity", () => {
  it("sorts calls into files read and modified, searches, commands and other tools", () => {
    const activity = collectToolActivity([
      call("read_file", { path: "src/a.ts" }),
      call("read_file", { path: "src/b.ts" }),
      call("edit_file", { path: "src/b.ts" }),
      call("write_file", { content: "x", path: "src/c.ts" }),
      call("grep_search", { path: "src", pattern: "TODO" }),
      call("file_glob_search", { include: "*.md" }),
      call("exec_shell_command", { command: "npm test" }),
      call(LOAD_TOOLS, { names: ["read_file"] }),
      call("get_weather", { city: "Oslo" }),
      call("get_weather", { city: "Rome" }),
    ]);

    expect(activity).toEqual({
      commandCount: 1,
      commands: ["npm test"],
      modified: ["src/b.ts", "src/c.ts"],
      read: ["src/a.ts"],
      searched: ["'TODO' in src", "'*.md'"],
      tools: { get_weather: 2 },
    });
  });

  it("lists paths under a call's working directory relative to it", () => {
    const cwd = "/work/repo";
    const activity = collectToolActivity([
      { ...call("read_file", { path: "/work/repo/src/a.ts" }), cwd },
      { ...call("grep_search", { path: "/work/repo", pattern: "TODO" }), cwd },
      { ...call("read_file", { path: "/work/repository/b.ts" }), cwd },
    ]);

    expect(activity.read).toEqual(["src/a.ts", "/work/repository/b.ts"]);
    expect(activity.searched).toEqual(["'TODO'"]);
  });

  it("reads a leading ~ as the home folder", () => {
    const activity = collectToolActivity([
      { ...call("read_file", { path: "~/repo/src/a.ts" }), cwd: "/home/me/repo", home: "/home/me" },
      { ...call("read_file", { path: "~/notes.md" }), cwd: "/home/me/repo", home: "/home/me" },
    ]);

    expect(activity.read).toEqual(["src/a.ts", "~/notes.md"]);
  });

  it("adds to what earlier calls did", () => {
    const earlier = collectToolActivity([call("read_file", { path: "a.ts" })]);
    const activity = collectToolActivity([call("edit_file", { path: "a.ts" })], earlier);

    expect(activity.read).toEqual([]);
    expect(activity.modified).toEqual(["a.ts"]);
  });
});

describe("mergeToolActivity", () => {
  it("keeps the last commands and counts every one", () => {
    const commands = (n: number): ToolActivity => ({
      ...emptyToolActivity(),
      commandCount: n,
      commands: Array.from({ length: n }, (_, i) => `cmd ${i}`),
    });
    const merged = mergeToolActivity(commands(TOOL_ACTIVITY_MAX_COMMANDS), commands(2));

    expect(merged.commandCount).toBe(TOOL_ACTIVITY_MAX_COMMANDS + 2);
    expect(merged.commands).toHaveLength(TOOL_ACTIVITY_MAX_COMMANDS);
    expect(merged.commands.at(-1)).toBe("cmd 1");
  });
});

describe("formatToolActivity", () => {
  it("writes nothing for no activity", () => {
    expect(isToolActivityEmpty(emptyToolActivity())).toBe(true);
    expect(formatToolActivity(emptyToolActivity())).toBe("");
  });

  it("lists each kind on a line and counts what it leaves out", () => {
    const read = Array.from({ length: TOOL_ACTIVITY_MAX_LISTED + 2 }, (_, i) => `f${i}`);
    const text = formatToolActivity({
      commandCount: 3,
      commands: ["npm test"],
      modified: ["a.ts"],
      read,
      searched: [],
      tools: { get_weather: 2, ping: 1 },
    });

    expect(text.split("\n")).toEqual([
      "Tool activity so far:",
      "- Files modified: a.ts",
      `- Files read: ${read.slice(0, TOOL_ACTIVITY_MAX_LISTED).join(", ")} (+2 more)`,
      "- Commands run (last 1 of 3): `npm test`",
      "- Other tools: get_weather ×2, ping",
    ]);
  });

  it("fences a command holding backticks with more of them", () => {
    const commands = ["echo `date` now", "`pwd`"];
    const text = formatToolActivity({ ...emptyToolActivity(), commandCount: commands.length, commands });

    expect(text).toContain("``echo `date` now``; `` `pwd` ``");
  });
});
