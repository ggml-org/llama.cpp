import { STREAMED_TEXT_FADE } from "../constants";

export interface StreamedTextFadeOptions {
  /** Elements whose text never fades in, such as code blocks. */
  skipSelector?: string;
  /**
   * Elements whose own text nodes are left as they are, while text deeper inside them still fades in.
   * Name the parents a framework manages the children of: it would lose track of a text node that was split.
   */
  keepTextSelector?: string;
}

function prefersReducedMotion(): boolean {
  return window.matchMedia(STREAMED_TEXT_FADE.REDUCED_MOTION_QUERY).matches;
}

/**
 * Fades `word` in once, from `elapsed` ms into the fade, unless the user asked for less motion.
 * @returns the animation, to act on its end.
 */
export function fadeInWord(word: HTMLElement, elapsed = 0): Animation | undefined {
  const { DURATION_MS, EASING, KEYFRAMES } = STREAMED_TEXT_FADE;

  if (prefersReducedMotion()) return;

  const animation = word.animate([...KEYFRAMES], { duration: DURATION_MS, easing: EASING });

  animation.currentTime = elapsed;

  return animation;
}

/** Whether `word` is `before` that grew; a part of whitespace stays only whitespace. */
function grows(before: string, word: string): boolean {
  return before.trim() ? word.startsWith(before.trimEnd()) : !word.trim();
}

/**
 * Keys for the words of a line that is written again as it streams, for a keyed each block: a word keeps
 * its key while it only grows, so it fades in once, and gets a new one when it is replaced.
 * @param previous the words and keys of the line as it was, changed in place to the line as it is
 */
export function keyStreamedWords(
  previous: { key: number; word: string }[],
  words: string[],
): number[] {
  let nextKey = previous.reduce((max, { key }) => Math.max(max, key), -1) + 1;

  previous.length = Math.min(previous.length, words.length);

  words.forEach((word, index) => {
    const before = previous[index];

    previous[index] = {
      key: before && grows(before.word, word) ? before.key : nextKey++,
      word,
    };
  });

  return previous.map(({ key }) => key);
}

/**
 * Text that came in at one time, as offsets into the text of the node. It is held back (`shownAt` unset)
 * while the line it is on is still being written.
 */
interface Arrival {
  start: number;
  end: number;
  shownAt?: number;
}

/** A word that is wrapped to fade in, at its offset into the text of the node. */
interface PlacedWord {
  start: number;
  word: HTMLElement;
}

/** Where `after` differs from `before`: from `start` to `oldEnd` in `before`, to `end` in `after`. */
function changedRange(before: string, after: string) {
  const limit = Math.min(before.length, after.length);
  let start = 0;
  let tail = 0;

  while (start < limit && before[start] === after[start]) start++;

  while (
    tail < limit - start &&
    before[before.length - 1 - tail] === after[after.length - 1 - tail]
  ) {
    tail++;
  }

  return { end: after.length - tail, oldEnd: before.length - tail, start };
}

/** The box of the last line `word` is on. */
function lastLineBox(word: HTMLElement): DOMRect {
  const boxes = word.getClientRects();

  return boxes[boxes.length - 1] ?? word.getBoundingClientRect();
}

/**
 * Fades in the text that is added to `node` from now on, a line at a time: a line is held back while it is
 * written, and fades in whole once the text goes on below it, no text comes for a while, or it stops. The
 * text may be rendered again at any time (as Markdown is, while it streams): a line that is still fading goes
 * on from where it was, and one that is done is plain text again, so no wrapper or animation is left behind.
 *
 * Text that is in `node` at the call never fades in, and neither does a text node directly inside `node`
 * or inside an element that `keepTextSelector` names.
 * @returns what stops it; the line that is held back then fades in.
 */
export function fadeInStreamedText(
  node: HTMLElement,
  options: StreamedTextFadeOptions = {},
): () => void {
  const { skipSelector, keepTextSelector } = options;
  const { DURATION_MS, HOLD_IDLE_MS, MAX_CHARS_PER_UPDATE, WORD_REGEX } = STREAMED_TEXT_FADE;
  const words = new WeakSet<Element>();
  const observer = new MutationObserver(update);
  let arrivals: Arrival[] = [];
  let shownText = textOf(textNodes());
  let stopped = false;
  let idleTimer: ReturnType<typeof setTimeout> | undefined;

  function textOf(texts: Text[]): string {
    return texts.map((text) => text.data).join("");
  }

  function textNodes(): Text[] {
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
      acceptNode: (current) =>
        skipSelector && current instanceof Element && current.matches(skipSelector)
          ? NodeFilter.FILTER_REJECT
          : NodeFilter.FILTER_ACCEPT,
    });
    const texts: Text[] = [];

    while (walker.nextNode()) {
      if (walker.currentNode instanceof Text && isOwnText(walker.currentNode)) {
        texts.push(walker.currentNode);
      }
    }

    return texts;
  }

  // the text a framework keeps between the blocks it renders moves when a block is added, so it is not counted
  function isOwnText(text: Text): boolean {
    const parent = text.parentElement;

    return (
      parent !== null && parent !== node && !(keepTextSelector && parent.matches(keepTextSelector))
    );
  }

  function arrivalAt(offset: number): Arrival | undefined {
    return arrivals.find((arrival) => arrival.start <= offset && offset < arrival.end);
  }

  function isHeld(offset: number): boolean {
    const arrival = arrivalAt(offset);

    return arrival !== undefined && arrival.shownAt === undefined;
  }

  /** Shows the held text before `offset`, from `time` on. */
  function showBefore(offset: number, time: number) {
    arrivals = arrivals.flatMap((arrival) => {
      if (arrival.shownAt !== undefined || arrival.start >= offset) return [arrival];
      if (arrival.end <= offset) return [{ ...arrival, shownAt: time }];

      return [
        { ...arrival, end: offset, shownAt: time },
        { ...arrival, start: offset },
      ];
    });
  }

  function unwrap(word: HTMLElement) {
    const parent = word.parentNode;

    if (!parent) return;

    word.replaceWith(...word.childNodes);
    parent.normalize();
  }

  function wrap(text: Text, start: number): PlacedWord[] {
    const placed: PlacedWord[] = [];
    let offset = start;

    text.replaceWith(
      ...(text.data.match(WORD_REGEX) ?? []).map((part) => {
        const at = offset;

        offset += part.length;

        if (!part.trim()) return part;

        const word = document.createElement("span");

        word.textContent = part;
        words.add(word);
        placed.push({ start: at, word });

        return word;
      }),
    );

    return placed;
  }

  /** Wraps the text of the arrivals, shows the lines that are full and keeps the line being written hidden. */
  function paint(now: number) {
    if (arrivals.length === 0) return;

    // from right to left, so that a split leaves the offsets before it as they were
    const rightFirst = [...arrivals].sort((a, b) => b.start - a.start);
    const first = rightFirst[rightFirst.length - 1].start;
    const placed: PlacedWord[] = [];
    let offset = 0;

    for (const text of textNodes()) {
      const start = offset;

      offset += text.length;

      if (offset <= first) continue;

      if (words.has(text.parentElement!)) {
        placed.push({ start, word: text.parentElement! });
        continue;
      }

      for (const arrival of rightFirst) {
        const from = Math.max(arrival.start - start, 0);
        const to = Math.min(arrival.end - start, text.length);

        if (from >= to) continue;

        const arrived = from > 0 ? text.splitText(from) : text;

        if (to - from < arrived.length) arrived.splitText(to - from);

        placed.push(...wrap(arrived, start + from));

        if (from === 0) break;
      }
    }

    placed.sort((a, b) => a.start - b.start);

    const held = placed.filter(({ start }) => isHeld(start));
    const last = held[held.length - 1];

    if (last && stopped) showBefore(Infinity, now);
    else if (last) {
      // the line of the last word is the one being written; held words above it are on full lines
      const line = lastLineBox(last.word);
      const writing = held.find(
        ({ word }) => lastLineBox(word).bottom > line.top + line.height / 2,
      );

      showBefore(writing?.start ?? last.start, now);
    }

    for (const { start, word } of placed) {
      const arrival = arrivalAt(start);

      if (!arrival) continue;

      if (arrival.shownAt === undefined) {
        word.style.opacity = "0";
      } else if (word.getAnimations().length === 0) {
        word.style.removeProperty("opacity");

        const animation = fadeInWord(word, now - arrival.shownAt);

        if (animation) animation.onfinish = () => unwrap(word);
        else unwrap(word);
      }
    }

    clearTimeout(idleTimer);

    if (arrivals.some((arrival) => arrival.shownAt === undefined)) {
      idleTimer = setTimeout(() => showHeld(), HOLD_IDLE_MS);
    }
  }

  function showHeld() {
    const now = performance.now();

    showBefore(Infinity, now);
    paint(now);
    // only the changes made by paint are left, and they are not new text
    observer.takeRecords();
  }

  function update() {
    const now = performance.now();
    const current = textOf(textNodes());
    const changed = changedRange(shownText, current);
    const shift = changed.end - changed.oldEnd;
    const move = (offset: number, inChange: number) =>
      offset <= changed.start ? offset : offset >= changed.oldEnd ? offset + shift : inChange;

    // new text can come before other text, not only at the end;
    // text that changed (Markdown syntax that closed) takes its arrivals with it
    arrivals = arrivals.flatMap((arrival) => {
      const start = move(arrival.start, changed.end);
      const end = move(arrival.end, changed.start);

      return [
        { ...arrival, end: Math.min(end, changed.start), start },
        { ...arrival, end, start: Math.max(start, changed.end) },
      ].filter(
        (part) =>
          part.start < part.end && (part.shownAt === undefined || now - part.shownAt < DURATION_MS),
      );
    });

    const added = changed.end - changed.start;

    if (prefersReducedMotion()) arrivals = [];
    else if (added > 0 && added <= MAX_CHARS_PER_UPDATE) {
      arrivals.push({ end: changed.end, start: changed.start });
    }

    shownText = current;
    paint(now);
    // only the changes made above are left, and they are not new text
    observer.takeRecords();
  }

  observer.observe(node, { characterData: true, childList: true, subtree: true });

  return () => {
    stopped = true;
    showHeld();
    // a render that comes right after the stop still finds the fading lines
    setTimeout(() => observer.disconnect(), DURATION_MS);
  };
}
