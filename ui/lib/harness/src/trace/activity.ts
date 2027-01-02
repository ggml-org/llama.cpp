// What the tool calls of a stretch of conversation acted on, kept in code rather than left to a summary: a
// compaction that replaces those calls with prose would otherwise lose the files a run read and changed.

/** What a stretch of tool calls acted on. */
export interface ToolActivity {
  /** Paths written or edited, in the order first touched. */
  modified: string[];
  /** Paths read or viewed and not modified. */
  read: string[];
  /** Searches, e.g. `'TODO' in src`. */
  searched: string[];
  /** The last commands run, oldest first. */
  commands: string[];
  /** Commands run in all, the ones no longer listed included. */
  commandCount: number;
  /** Calls of every other tool, by name. */
  tools: Record<string, number>;
}

/** Commands an activity lists: the last ones run. */
export const TOOL_ACTIVITY_MAX_COMMANDS = 10;
/** Longest command listed before it is cut with "...". */
export const TOOL_ACTIVITY_MAX_COMMAND_CHARS = 120;
/** Items a list shows in the text before the rest is counted. */
export const TOOL_ACTIVITY_MAX_LISTED = 40;

/** The text an activity reads as, for the model and for people. */
export const TOOL_ACTIVITY_TEXT = {
  commands: (shown: number, all: number) => (shown < all ? `Commands run (last ${shown} of ${all})` : "Commands run"),
  heading: "Tool activity so far:",
  modified: "Files modified",
  more: (n: number) => `+${n} more`,
  read: "Files read",
  searched: "Searched",
  times: (n: number) => `×${n}`,
  tools: "Other tools",
} as const;

export function emptyToolActivity(): ToolActivity {
  return { commandCount: 0, commands: [], modified: [], read: [], searched: [], tools: {} };
}

export function isToolActivityEmpty(activity: ToolActivity): boolean {
  return (
    activity.modified.length === 0 &&
    activity.read.length === 0 &&
    activity.searched.length === 0 &&
    activity.commandCount === 0 &&
    Object.keys(activity.tools).length === 0
  );
}

/** A path's leading `~`, which stands for the home folder. */
const HOME_PREFIX = /^~(?=\/|$)/;

/**
 * `path` relative to `cwd` when it lies under it, "." for `cwd` itself; any other path as given. A leading `~`
 * stands for `home`.
 */
export function pathUnder(path: string, cwd?: string, home?: string): string {
  const base = cwd?.replace(/\/+$/, "");
  const full = home ? path.replace(HOME_PREFIX, home.replace(/\/+$/, "")) : path;

  if (!base) return path;

  if (full === base) return ".";

  return full.startsWith(`${base}/`) ? full.slice(base.length + 1) : path;
}

function union(earlier: readonly string[], later: readonly string[]): string[] {
  return [...new Set([...earlier, ...later])];
}

/** One activity after another, e.g. what a compaction carried over and what came since. */
export function mergeToolActivity(earlier: ToolActivity, later: ToolActivity): ToolActivity {
  const modified = union(earlier.modified, later.modified);
  const tools = { ...earlier.tools };

  for (const [name, n] of Object.entries(later.tools)) tools[name] = (tools[name] ?? 0) + n;

  return {
    commandCount: earlier.commandCount + later.commandCount,
    commands: [...earlier.commands, ...later.commands].slice(-TOOL_ACTIVITY_MAX_COMMANDS),
    modified,
    read: union(earlier.read, later.read).filter((path) => !modified.includes(path)),
    searched: union(earlier.searched, later.searched),
    tools,
  };
}

function listed(items: readonly string[]): string {
  const shown = items.slice(0, TOOL_ACTIVITY_MAX_LISTED).join(", ");
  const rest = items.length - TOOL_ACTIVITY_MAX_LISTED;

  return rest > 0 ? `${shown} (${TOOL_ACTIVITY_TEXT.more(rest)})` : shown;
}

const CODE_TICK = "`";

/** Text as Markdown inline code, fenced by more backticks than any run of them inside it. */
function inlineCode(text: string): string {
  const longestRun = Math.max(0, ...(text.match(/`+/g) ?? []).map((run) => run.length));
  const fence = CODE_TICK.repeat(longestRun + 1);
  const pad = text.startsWith(CODE_TICK) || text.endsWith(CODE_TICK) ? " " : "";

  return `${fence}${pad}${text}${pad}${fence}`;
}

function shortCommand(command: string): string {
  const oneLine = command.replace(/\s+/g, " ").trim();

  return oneLine.length > TOOL_ACTIVITY_MAX_COMMAND_CHARS
    ? `${oneLine.slice(0, TOOL_ACTIVITY_MAX_COMMAND_CHARS - 3)}...`
    : oneLine;
}

/** The activity as a short list, one line a kind; empty when there was none. */
export function formatToolActivity(activity: ToolActivity): string {
  const { commandCount, commands, modified, read, searched, tools } = activity;
  const lines: string[] = [];

  if (modified.length) lines.push(`- ${TOOL_ACTIVITY_TEXT.modified}: ${listed(modified)}`);

  if (read.length) lines.push(`- ${TOOL_ACTIVITY_TEXT.read}: ${listed(read)}`);

  if (searched.length) lines.push(`- ${TOOL_ACTIVITY_TEXT.searched}: ${listed(searched)}`);

  if (commands.length) {
    const shown = commands.map((command) => inlineCode(shortCommand(command))).join("; ");

    lines.push(`- ${TOOL_ACTIVITY_TEXT.commands(commands.length, commandCount)}: ${shown}`);
  }

  const others = Object.entries(tools).map(([name, n]) => (n > 1 ? `${name} ${TOOL_ACTIVITY_TEXT.times(n)}` : name));

  if (others.length) lines.push(`- ${TOOL_ACTIVITY_TEXT.tools}: ${listed(others)}`);

  return lines.length ? [TOOL_ACTIVITY_TEXT.heading, ...lines].join("\n") : "";
}
