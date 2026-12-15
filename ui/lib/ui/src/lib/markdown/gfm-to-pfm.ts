// Rewrites GitHub Flavored Markdown, as models write it, to the PFM dialect the mdsvex parser reads.
// It changes only what the PFM tokenizer would read differently; code spans and fences pass through.

import { NEWLINE, NEWLINE_REGEX } from "#lib/markdown/text.js";

export interface GfmToPfmOptions {
  /** Keep raw HTML for the sanitizer instead of showing it as text. */
  allowHtml?: boolean;
  disableMath?: boolean;
}

export interface StreamedPfm {
  /** A `$$` block at the end has no closing line yet, and is left out of `source`. */
  mathPending: boolean;
  source: string;
}

const FENCE_OPEN = /^(\s*(?:>\s*)*)(`{3,}|~{3,})(.*)$/;
const MATH_FLOW_DELIMITER = /^(\s*(?:>\s*)*)\$\$\s*$/;
// a formula that starts on the line of its opening `$$`, or ends on the line of its closing one
const MATH_FLOW_OPEN_WITH_TEXT = /^(\s*(?:>\s*)*)\$\$(?!\$)(.*\S.*)$/;
const MATH_FLOW_CLOSE_WITH_TEXT = /^(.*\S)\s*\$\$\s*$/;
const MATH_DELIMITER = "$$";
// a tilde fence may hold backtick fences, so its backtick form is longer than those
const TILDE_FENCE_BACKTICKS = 8;
const SETEXT_UNDERLINE = /^ {0,3}(=+|-+)\s*$/;
const SETEXT_H1_CHAR = "=";
// a paragraph that starts like this is not a setext heading's text
const CONTAINER_START = /^\s*(?:[-+*]\s|\d+[.)]\s|>|\|)/;
const LIST_ITEM_START = /^\s*(?:[-+*]|\d+[.)])\s/;
const LINK_DEFINITION = /^ {0,3}\[([^\]\n]+)\]:\s*\S/gm;
const BLOCK_DIRECTIVE = /^([ \t>]*(?:(?:[-+*]|\d+[.)])\s+)?)(::+[A-Za-z])/gm;
const INLINE_DIRECTIVE = /^:[A-Za-z][\w-]*[[{]/;
const URI_AUTOLINK = /^<[A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*>/;
const EMAIL_AUTOLINK =
  /^<([\w.!#$%&'*+/=?^`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)>/;
const HTML_TAG = /^<(?:\/?[A-Za-z][^<>]*|!--[\s\S]*?--)>/;
const REFERENCE_LABEL = /^\[([^\]\n]*)\]/;
const WORD_CHAR = /[A-Za-z0-9À-ɏ]/;
const MATH_FENCE_OPEN = "```math";
const BACKTICK = "`";
const FOOTNOTE_PREFIX = "^";
const SPACE = " ";
const STRONG_DELIMITER = "**";
const REFERENCE_JOIN = "][";
const ESCAPED_REFERENCE_JOIN = "]\\[";
const ATX_H1_MARKER = "#";
const ATX_H2_MARKER = "##";
const MIN_FENCE_LENGTH = 3;
// `$x$` and `$$x$$` are math, a longer run of dollars is not
const MAX_MATH_DELIMITER_LENGTH = 2;
// PFM reads one tilde as subscript, GFM as text
const SUBSCRIPT_DELIMITER_LENGTH = 1;
const EDGE_WHITESPACE = /^\s|\s$/;
const LINE_END_WITH_SPACE = /\s*\n\s*/g;
/** The characters the PFM tokenizer reads differently from GFM. */
const CHAR = {
  ASTERISK: "*",
  BACKSLASH: "\\",
  CLOSE_BRACKET: "]",
  COLON: ":",
  DOLLAR: "$",
  LESS_THAN: "<",
  OPEN_BRACE: "{",
  OPEN_BRACKET: "[",
  TILDE: "~",
} as const;

function escapeChar(char: string): string {
  return `${CHAR.BACKSLASH}${char}`;
}

interface InlineContext {
  allowHtml: boolean;
  math: boolean;
  definitions: Set<string>;
}

function runLength(text: string, start: number, char: string): number {
  let end = start;

  while (text[end] === char) end++;

  return end - start;
}

/** Index of the next run of exactly `length` `char`s, or -1. */
function findClosingRun(
  text: string,
  from: number,
  char: string,
  length: number,
): number {
  let index = from;

  while (index < text.length) {
    if (text[index] === CHAR.BACKSLASH && char !== BACKTICK) {
      index += 2;

      continue;
    }

    if (text[index] === char) {
      const run = runLength(text, index, char);

      if (run === length) return index;

      index += run;

      continue;
    }

    index++;
  }

  return -1;
}

function longestRun(text: string, char: string): number {
  let longest = 0;

  for (let index = 0; index < text.length; index++) {
    if (text[index] !== char) continue;

    const run = runLength(text, index, char);

    longest = Math.max(longest, run);
    index += run;
  }

  return longest;
}

function inlineMath(latex: string): string {
  const fence = BACKTICK.repeat(longestRun(latex, BACKTICK) + 1);
  const pad = latex.includes(BACKTICK) ? SPACE : "";

  return `$${fence}${pad}${latex.replace(NEWLINE_REGEX, SPACE).trim()}${pad}${fence}$`;
}

/** End index of a `**bold**` whose delimiters touch a word character, which PFM does not read as strong. */
function intrawordStrongEnd(text: string, start: number): number {
  const close = text.indexOf(STRONG_DELIMITER, start + 2);

  if (close === -1) return -1;

  const inner = text.slice(start + 2, close);

  if (
    !inner ||
    inner.includes(NEWLINE) ||
    EDGE_WHITESPACE.test(inner) ||
    text[close + 2] === CHAR.ASTERISK
  )
    return -1;

  const touchesWord =
    WORD_CHAR.test(text[start - 1] ?? "") ||
    WORD_CHAR.test(text[close + 2] ?? "");

  return touchesWord ? close : -1;
}

function convertInline(text: string, context: InlineContext): string {
  let output = "";
  let index = 0;

  while (index < text.length) {
    const char = text[index];

    if (char === CHAR.BACKSLASH) {
      output += text.slice(index, index + 2);
      index += 2;

      continue;
    }

    if (char === BACKTICK) {
      const run = runLength(text, index, BACKTICK);
      const close = findClosingRun(text, index + run, BACKTICK, run);
      const end = close === -1 ? index + run : close + run;

      output += text.slice(index, end);
      index = end;

      continue;
    }

    if (char === CHAR.DOLLAR && context.math) {
      const run = runLength(text, index, CHAR.DOLLAR);
      const close =
        run <= MAX_MATH_DELIMITER_LENGTH
          ? findClosingRun(text, index + run, CHAR.DOLLAR, run)
          : -1;

      if (close > index + run) {
        output += inlineMath(text.slice(index + run, close));
        index = close + run;

        continue;
      }

      output += text.slice(index, index + run);
      index += run;

      continue;
    }

    if (
      char === CHAR.ASTERISK &&
      text[index + 1] === CHAR.ASTERISK &&
      text[index + 2] !== CHAR.ASTERISK
    ) {
      const close = intrawordStrongEnd(text, index);

      if (close !== -1) {
        output += `<strong>${convertInline(text.slice(index + 2, close), context)}</strong>`;
        index = close + 2;

        continue;
      }
    }

    // [^label] is a footnote, any other ^ would open superscript
    const isFootnoteMark =
      char === FOOTNOTE_PREFIX && text[index - 1] === CHAR.OPEN_BRACKET;

    if (
      char === CHAR.OPEN_BRACE ||
      (char === FOOTNOTE_PREFIX && !isFootnoteMark)
    ) {
      output += escapeChar(char);
      index++;

      continue;
    }

    if (char === CHAR.TILDE) {
      const run = runLength(text, index, CHAR.TILDE);

      output +=
        run === SUBSCRIPT_DELIMITER_LENGTH
          ? escapeChar(CHAR.TILDE)
          : text.slice(index, index + run);
      index += run;

      continue;
    }

    if (char === CHAR.COLON && INLINE_DIRECTIVE.test(text.slice(index))) {
      output += escapeChar(CHAR.COLON);
      index++;

      continue;
    }

    if (char === CHAR.CLOSE_BRACKET && text[index + 1] === CHAR.OPEN_BRACKET) {
      const label = REFERENCE_LABEL.exec(text.slice(index + 1))?.[1];
      const isReference =
        label !== undefined &&
        (label.startsWith(FOOTNOTE_PREFIX) ||
          context.definitions.has(label.toLowerCase()));

      output +=
        isReference || label === "" ? REFERENCE_JOIN : ESCAPED_REFERENCE_JOIN;
      index += 2;

      continue;
    }

    if (char === CHAR.LESS_THAN) {
      const rest = text.slice(index);
      const uri = URI_AUTOLINK.exec(rest)?.[0];

      if (uri) {
        output += uri;
        index += uri.length;

        continue;
      }

      const email = EMAIL_AUTOLINK.exec(rest);

      if (email) {
        output += `[${email[1]}](mailto:${email[1]})`;
        index += email[0].length;

        continue;
      }

      const tag = context.allowHtml ? HTML_TAG.exec(rest)?.[0] : undefined;

      if (tag) {
        output += tag;
        index += tag.length;

        continue;
      }

      output += escapeChar(CHAR.LESS_THAN);
      index++;

      continue;
    }

    output += char;
    index++;
  }

  return output;
}

function convertProse(lines: string[], context: InlineContext): string {
  const text = lines
    .join(NEWLINE)
    .replace(BLOCK_DIRECTIVE, (_match, prefix: string, name: string) => {
      return `${prefix}\\${name}`;
    });

  return convertInline(text, context);
}

// the converted lines, and where an unclosed `$$` block starts in them
function convertLines(
  source: string,
  options: GfmToPfmOptions,
): { lines: string[]; openMathStart: number | null } {
  const context: InlineContext = {
    allowHtml: options.allowHtml ?? false,
    definitions: new Set(),
    math: !options.disableMath,
  };

  for (const match of source.matchAll(LINK_DEFINITION)) {
    context.definitions.add(match[1].toLowerCase());
  }

  const output: string[] = [];

  let prose: string[] = [];
  let fence: { char: string; length: number; output: string } | null = null;
  let inMathFlow = false;
  let mathFlowPrefix = "";
  let mathFlowStart = 0;

  const flushProse = () => {
    if (prose.length) output.push(convertProse(prose, context));

    prose = [];
  };

  for (const line of source.split(NEWLINE)) {
    if (fence) {
      const close = FENCE_OPEN.exec(line);
      const closes =
        close &&
        close[2][0] === fence.char &&
        close[2].length >= fence.length &&
        !close[3].trim();

      output.push(
        closes
          ? `${close[1]}${fence.char === BACKTICK ? close[2] : fence.output}`
          : line,
      );

      if (closes) fence = null;

      continue;
    }

    if (inMathFlow) {
      const close = MATH_FLOW_DELIMITER.exec(line);
      const closeWithText = close ? null : MATH_FLOW_CLOSE_WITH_TEXT.exec(line);

      if (closeWithText) {
        output.push(
          closeWithText[1],
          `${mathFlowPrefix}${BACKTICK.repeat(MIN_FENCE_LENGTH)}`,
        );
      } else {
        output.push(
          close ? `${close[1]}${BACKTICK.repeat(MIN_FENCE_LENGTH)}` : line,
        );
      }

      if (close || closeWithText) inMathFlow = false;

      continue;
    }

    const open = FENCE_OPEN.exec(line);

    if (open && !(open[2][0] === BACKTICK && open[3].includes(BACKTICK))) {
      flushProse();
      const fenceOutput =
        open[2][0] === BACKTICK
          ? open[2]
          : BACKTICK.repeat(Math.max(open[2].length, TILDE_FENCE_BACKTICKS));

      fence = { char: open[2][0], length: open[2].length, output: fenceOutput };
      output.push(`${open[1]}${fenceOutput}${open[3]}`);

      continue;
    }

    const mathOpen = context.math ? MATH_FLOW_DELIMITER.exec(line) : null;

    if (mathOpen) {
      flushProse();
      inMathFlow = true;
      mathFlowStart = output.length;
      mathFlowPrefix = mathOpen[1];
      output.push(`${mathOpen[1]}${MATH_FENCE_OPEN}`);

      continue;
    }

    const mathOpenWithText = context.math
      ? MATH_FLOW_OPEN_WITH_TEXT.exec(line)
      : null;

    // `$$a = b$$` on one line stays inline math
    if (mathOpenWithText && !mathOpenWithText[2].includes(MATH_DELIMITER)) {
      flushProse();
      inMathFlow = true;
      mathFlowStart = output.length;
      mathFlowPrefix = mathOpenWithText[1];
      output.push(
        `${mathFlowPrefix}${MATH_FENCE_OPEN}`,
        `${mathFlowPrefix}${mathOpenWithText[2].trim()}`,
      );

      continue;
    }

    if (!line.trim()) {
      flushProse();
      output.push(line);

      continue;
    }

    const underline = prose.length ? SETEXT_UNDERLINE.exec(line) : null;

    // PFM has only ATX headings
    if (underline && !CONTAINER_START.test(prose[0])) {
      const marker =
        underline[1][0] === SETEXT_H1_CHAR ? ATX_H1_MARKER : ATX_H2_MARKER;
      const heading = convertProse(prose, context).replace(
        LINE_END_WITH_SPACE,
        SPACE,
      );

      prose = [];
      output.push(`${marker} ${heading.trim()}`, "");

      continue;
    }

    // a code span does not run from one list item into the next
    if (LIST_ITEM_START.test(line)) flushProse();

    prose.push(line);
  }

  flushProse();

  return { lines: output, openMathStart: inMathFlow ? mathFlowStart : null };
}

export function gfmToPfm(
  source: string,
  options: GfmToPfmOptions = {},
): string {
  return convertLines(source, options).lines.join(NEWLINE);
}

/** Like gfmToPfm, for text that may still grow: half a formula is not given to the parser. */
export function gfmToPfmStreamed(
  source: string,
  options: GfmToPfmOptions = {},
): StreamedPfm {
  const { lines, openMathStart } = convertLines(source, options);
  const mathPending = openMathStart !== null;

  return {
    mathPending,
    source: (mathPending ? lines.slice(0, openMathStart) : lines).join(NEWLINE),
  };
}
