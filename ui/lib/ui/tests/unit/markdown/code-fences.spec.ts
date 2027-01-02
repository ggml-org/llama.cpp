import { splitGluedClosingCodeFences } from "#lib/markdown/code-fences.js";
import { describe, expect, it } from "vite-plus/test";

describe("splitGluedClosingCodeFences", () => {
  it("splits text glued to a closing fence onto its own line", () => {
    const input =
      "```ts\nlet foo = 'bar';\n```create this file on [Desktop](file:///a/b/)";

    expect(splitGluedClosingCodeFences(input)).toBe(
      "```ts\nlet foo = 'bar';\n```\ncreate this file on [Desktop](file:///a/b/)",
    );
  });

  it("leaves a well-formed code block untouched", () => {
    const input =
      "```ts\nlet foo = 'bar';\n```\ncreate this file on [Desktop](file:///a/b/)";

    expect(splitGluedClosingCodeFences(input)).toBe(input);
  });

  it("leaves content without fences untouched", () => {
    expect(splitGluedClosingCodeFences("hello world")).toBe("hello world");
  });

  it("keeps nested markdown fences inside a block intact", () => {
    const input = "```md\n# Example\n```python\nprint(1)\n```\n```";

    expect(splitGluedClosingCodeFences(input)).toBe(input);
  });

  it("splits every glued closing fence when several blocks are present", () => {
    const input = "```ts\na\n```first words\n\n```js\nb\n```second words";

    expect(splitGluedClosingCodeFences(input)).toBe(
      "```ts\na\n```\nfirst words\n\n```js\nb\n```\nsecond words",
    );
  });

  it("leaves a still-open fence untouched", () => {
    const input = "```ts\nlet foo = 1;";

    expect(splitGluedClosingCodeFences(input)).toBe(input);
  });
});
