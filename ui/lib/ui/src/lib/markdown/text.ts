export const NEWLINE = "\n";
export const NEWLINE_REGEX = /\n/g;
export const LINE_BREAK_HTML = "<br>";

const HTML_SPECIAL_CHAR_REGEX = /[&<>"]/g;
const HTML_ESCAPES: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
};

/** Text as HTML that shows it as written. */
export function escapeHtml(text: string): string {
  return text.replace(HTML_SPECIAL_CHAR_REGEX, (char) => HTML_ESCAPES[char]);
}
