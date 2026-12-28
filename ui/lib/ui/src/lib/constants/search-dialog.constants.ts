/** Labels of a SearchDialog: its hidden title, field, close key and keyboard hints. */
export const SEARCH_DIALOG_TEXT = {
  BACK: "Back",
  CLOSE: "Close",
  CLOSE_SEARCH: "Close search",
  NAVIGATE: "Navigate",
  OPEN: "Open",
  TITLE: "Search",
} as const;

/** Key a SearchDialog's hints name for Escape. */
export const SEARCH_DIALOG_ESCAPE_KEY = "Esc";

/** Default id of a SearchDialog's listbox, for the field's `aria-controls`. */
export const SEARCH_DIALOG_LISTBOX_ID = "search-results";
