/** How far (px) a sheet page slides as it fades in; nothing with reduced motion. */
export const SHEET_PAGE_SLIDE_PX = 12;

/** How long (ms) the page a sheet leaves takes to fade out, before the next one comes in. */
export const SHEET_PAGE_FADE_OUT_MS = 120;

/** How long (ms) the page a sheet goes to takes to fade and slide in. */
export const SHEET_PAGE_FADE_IN_MS = 200;

/** Labels of a sheet's corner key. */
export const SHEET_TEXT = {
	BACK: 'Back',
	CLOSE: 'Close'
} as const;

/**
 * Classes of a drawer's content when it holds a SheetHeader: the drag handle sits 0.5rem from the
 * top, clear of the corner key and of the title centered on that key.
 */
export const SHEET_CONTENT_CLASS = '[&>div:first-child]:mt-2';

/** Placeholder of a NativeSelect with no option picked. */
export const NATIVE_SELECT_PLACEHOLDER = 'Select';
