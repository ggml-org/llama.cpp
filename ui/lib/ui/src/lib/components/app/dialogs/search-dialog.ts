import type { Component } from "svelte";

/** A keyboard hint in a SearchDialog's footer: what the keys do, and the keys, as text or icons. */
export interface SearchDialogHint {
  /** Push the hint, and those after it, to the footer's far end. */
  end?: boolean;
  keys: (string | Component)[];
  label: string;
}
