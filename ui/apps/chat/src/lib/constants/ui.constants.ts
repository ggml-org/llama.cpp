import { MODEL_ICON } from './icons.constants';
import {
	SHORTCUT_MODELS,
	SHORTCUT_NEW_CHAT,
	SHORTCUT_SEARCH,
	SHORTCUT_SETTINGS
} from './keyboard-shortcuts.constants';
import { ROUTES } from './routes.constants';
import { UI_DATA_ATTRS as LIB_UI_DATA_ATTRS } from '@ggml-org/llama-ui/constants';
import Plus from '@lucide/svelte/icons/plus';
import Search from '@lucide/svelte/icons/search';
import Settings from '@lucide/svelte/icons/settings';
import { SidebarAction, TitlebarLayout, ToolSource } from '#lib/enums/index.ts';
import type { DesktopIconStripItem } from '#lib/types/index.ts';

export { COLLAPSIBLE_TRANSITION_MS } from '@ggml-org/llama-ui/constants';

/** Delay before a copied affordance resets from its check to the copy icon. */
export const COPY_FEEDBACK_RESET_MS = 1500;

/**
 * Parts of a message where right-click keeps the browser's own menu (open or
 * copy a link, save an image, copy code or a field), not the message actions.
 */
export const NATIVE_CONTEXT_MENU_SELECTOR =
	'a, img, video, audio, pre, code, input, textarea, [contenteditable="true"]';

/**
 * Open overlays that take Escape themselves, so what is under them leaves the key alone.
 * Not tooltips and hover cards, which only close on it.
 */
export const OPEN_OVERLAY_SELECTOR = [
	'[role="dialog"][data-state="open"]',
	'[role="alertdialog"][data-state="open"]',
	'[role="menu"][data-state="open"]',
	'[role="listbox"][data-state="open"]',
	'[data-slot="popover-content"][data-state="open"]'
].join(', ');

/**
 * A sidebar section under a dragged chat, or one being moved: the faint tint
 * of the sidebar's resize handle, edged like the handle while it is dragged.
 */
export const SIDEBAR_DRAG_HIGHLIGHT_CLASS =
	'bg-foreground/6 ring-1 ring-foreground/15 ring-inset [--sidebar-section-tint:6%]';

/** The fill of a row of the open sidebar under the pointer: one tint for its actions, conversations and the rows among them. */
export const SIDEBAR_ROW_HOVER_CLASS = 'hover:bg-foreground/10 hover:shadow-none';

/** The same fill, forced over the hover fill a component sets for itself. */
export const SIDEBAR_ROW_HOVER_FORCED_CLASS = 'hover:bg-foreground/10! hover:shadow-none!';

/**
 * A sidebar section whose heading is pointed at, or whose menu is open: a lighter tint than a drag's, with no edge, over the whole section.
 * `--sidebar-section-tint` hands the tint to the section's sticky "Show more" row, whose surface is opaque.
 */
export const SIDEBAR_SECTION_TINT_CLASS = 'md:bg-foreground/3 md:[--sidebar-section-tint:3%]';

/** A section's corners, which follow those of the rows inside its padding. */
export const SIDEBAR_SECTION_RADIUS_CLASS =
	'rounded-lg md:rounded-[calc(var(--radius-lg)+var(--sidebar-section-padding))]';

/** The same tint while the pointer is on the section's heading. */
export const SIDEBAR_SECTION_HOVER_CLASS =
	'md:[@media(hover:hover)]:[&:has(>:first-child:hover)]:bg-foreground/3 md:[@media(hover:hover)]:[&:has(>:first-child:hover)]:[--sidebar-section-tint:3%]';

/** How long the chats a section's "Show more" reveals take to fade in. */
export const SIDEBAR_ROW_FADE_MS = 200;

/** Chats a sidebar section shows before its "Show more" row. Recent shows more where the sidebar has room. */
export const SIDEBAR_SECTION_PREVIEW_COUNT = 6;

/** The element the sidebar's conversations scroll in. */
export const SIDEBAR_LIST_SCROLLER_ATTRIBUTE = 'data-sidebar-list-scroller';

/**
 * The "Show less" row of an opened section stays at the bottom of the sidebar
 * while the section scrolls under it, with room below it and a fade above
 * (see app.css). "Show more" is a plain row. A phone's list keeps 1.5rem clear at
 * its end for the fade above the pinned keys, which a sticky row stops short of, so
 * there the row sticks into it and its surface fills it to the edge.
 */
/**
 * A sidebar list whose rows sit flush, each taller by the gap they had, so the hover fill passes straight to the next row.
 * The first row gives back its half, which keeps its text where it was under the heading; the last one keeps its own, so the section's padding is the same under it as at its sides.
 */
export const SIDEBAR_FLUSH_ROWS_CLASS = 'md:[&>li:first-child]:-mt-px';

/** Room between a sidebar section's heading and its first row, in the part that folds, so a folded section has none. */
export const SIDEBAR_SECTION_LIST_CLASS = 'pt-4 md:pt-1';

export const SIDEBAR_SHOW_MORE_ROW_CLASS =
	'sidebar-show-more sticky bottom-0 z-10 pb-2 max-md:-bottom-6 max-md:pb-6';

/** Ids of the sidebar's conversation sections, for their folded state. */
export const SIDEBAR_SECTION_IDS = {
	/** Followed by the group id: one section per group. */
	GROUP_PREFIX: 'group:',
	PINNED: 'pinned',
	RECENT: 'recent'
} as const;

export const FORK_TREE_DEPTH_PADDING = 8;
export const SYSTEM_MESSAGE_PLACEHOLDER = 'System message';

/** Data attributes for app-level DOM contracts. */
export const UI_DATA_ATTRS = {
	...LIB_UI_DATA_ATTRS,
	ACTIVE: 'data-active',
	ACTIVE_TAB: 'data-active-tab',
	/** On every item of an attachments list. */
	ATTACHMENT: 'data-attachment',
	/** On <html> while the main chat form is expanded (a full-screen sheet on a phone). */
	CHAT_FORM_SHEET: 'data-chat-form-sheet',
	CONVERSATION_ROW: 'data-conversation-row',
	/** On the mention and the attachment being pointed at, while `MENTION_FOCUS` is set. */
	MENTION_ACTIVE: 'data-mention-active',
	/** On the chat form's card while a mention or the attachment it added is hovered. */
	MENTION_FOCUS: 'data-mention-focus',
	/** The file path of a mention badge, and of the attachment a mention added. */
	MENTION_PATH: 'data-mention-path',
	PICKER_INDEX: 'data-picker-index',
	RESULT_INDEX: 'data-result-index',
	THUMBNAIL_INDEX: 'data-thumbnail-index'
} as const;

export const TOOL_GROUP_LABELS = {
	[ToolSource.BROWSER]: 'Browser',
	[ToolSource.CUSTOM]: 'JSON Schema',
	// the machine llama-server runs on, which may not be the one in front of you
	[ToolSource.SERVER]: 'Computer'
} as const;

export const TOOL_SERVER_LABELS = {
	[ToolSource.BROWSER]: 'Browser Tools',
	[ToolSource.CUSTOM]: 'Custom Tools',
	[ToolSource.SERVER]: 'Server Tools'
} as const;

export const TOOLTIP_DELAY_DURATION = 500;

/**
 * Statistics units labels
 */
export const STATS_UNITS = {
	TOKENS_PER_SECOND: 'tk/s'
} as const;

export const DEFAULT_MOBILE_BREAKPOINT = 768;

/** Model rows mounted before the list scrolls; a local catalog can hold hundreds. */
export const MODEL_ROW_WINDOW = 50;

/** Models of one family shown before the rest fold behind a "show more" row. */
export const FAMILY_ROW_WINDOW = 6;

/** Recently used models kept per browser, most recent first. */
export const RECENT_MODEL_LIMIT = 20;

export const ICON_STRIP_TRANSITION_DURATION = 150;

/** Collapsed desktop sidebar strip width, matching its `md:w-12`. */
export const SIDEBAR_COLLAPSED_WIDTH = '3rem';
/** The settings dialog's width with its menu and without, which other wide dialogs match. */
export const SETTINGS_DIALOG_MAX_WIDTH = {
	WITH_MENU: 'md:max-w-236!',
	WITHOUT_MENU: 'md:max-w-176!'
} as const;
/** The settings dialog's height cap: as tall as General alone, so the menu does not make it taller. */
export const SETTINGS_DIALOG_MAX_HEIGHT = 'md:max-h-[min(calc(100vh-4rem),39.375rem)]!';
/** Bounds the expanded desktop sidebar can be dragged between. */
export const SIDEBAR_MIN_WIDTH = '20rem';
export const SIDEBAR_MAX_WIDTH = '32rem';
/** The desktop sidebar's inset from the top: up under the window buttons in a native window,
 *  below Chrome's title bar strip, and closer under a browser's own title bar. */
export const SIDEBAR_TOP_INSET: Record<TitlebarLayout, string> = {
	[TitlebarLayout.BROWSER]: '0.25rem',
	[TitlebarLayout.CHROME_OVERLAY]: 'calc(var(--titlebar-area-height) + 0.5rem)',
	[TitlebarLayout.NATIVE_OVERLAY]: '0.5rem',
	[TitlebarLayout.NONE]: '0.5rem'
};
/** How far past the title bar's sidebar toggle, in px, the pointer still shows it while the
 *  sidebar is closed: across from it and down below the title bar, around the window buttons. */
export const TITLEBAR_CORNER_REACH = { x: 24, y: 32 } as const;
/** Dragging the sidebar edge narrower than this snaps it to the pointer; letting go hides it. */
export const SIDEBAR_COLLAPSE_WIDTH = '9rem';
/** How far past its min or max width a drag can stretch the sidebar before it resists fully. */
export const SIDEBAR_OVERSTRETCH_PX = 80;
/** Grace after the pointer leaves the collapsed sidebar, before its keys hide, in case it comes back. */
export const SIDEBAR_PEEK_GRACE_MS = 300;
/** Spring-back duration when a drag ends outside the width bounds. */
export const SIDEBAR_SETTLE_MS = 300;
/** Duration of the sidebar's open and close slide, matching its `duration-200` transition. */
export const SIDEBAR_TOGGLE_MS = 200;
/** The sidebar's contents fading out while a phone's full-screen search covers them, and back in. */
export const SIDEBAR_CONTENT_FADE_MS = 200;

/** Phone sidebar reveal: the page slides aside by this share of the screen, up to the max width. */
export const SIDEBAR_REVEAL_RATIO = 0.8;
export const SIDEBAR_REVEAL_MAX_WIDTH = '20rem';
/** Duration of the phone sidebar reveal, matching the page's `duration-300` slide. */
export const SIDEBAR_REVEAL_MS = 300;
/** Wait after a tap in the phone sidebar closes it, before the tap's page or dialog appears. */
export const SIDEBAR_REVEAL_ACTION_DELAY_MS = 180;
/** A swipe that starts this close to the left edge can open the phone sidebar. */
export const SIDEBAR_REVEAL_EDGE_PX = 24;
/** Movement before a reveal swipe locks to a horizontal drag. */
export const SIDEBAR_REVEAL_SLOP_PX = 8;
/** A rightward swipe this long from anywhere on the page opens the phone sidebar too. */
export const SIDEBAR_REVEAL_SWIPE_PX = 16;
/** Share of the reveal a drag must cover to open or close the phone sidebar when let go slowly. */
export const SIDEBAR_REVEAL_COMMIT_RATIO = 0.3;
/** Release speed past which a drag opens or closes the phone sidebar the way it was heading. */
export const SIDEBAR_REVEAL_FLING_PX_PER_MS = 0.3;

/** Hold time before a phone conversation row opens its action menu. */
export const ROW_LONG_PRESS_MS = 450;
/** Drift that cancels a row hold, so scrolling still works. */
export const ROW_LONG_PRESS_SLOP_PX = 8;

/** Max height for tool-result code blocks (json / source / diff / streaming code). */
export const MAX_HEIGHT_CODE_BLOCK = '22rem';

/**
 * The sidebar's actions, all at its top: a new chat and a search, then the app around the chats -
 * the models, waiting behind their own setting, and the settings.
 */
export const SIDEBAR_ACTIONS_ITEMS: DesktopIconStripItem[] = [
	{
		action: SidebarAction.NEW_CHAT,
		icon: Plus,
		keys: SHORTCUT_NEW_CHAT,
		tooltip: 'New'
	},
	{ action: SidebarAction.SEARCH, icon: Search, keys: SHORTCUT_SEARCH, tooltip: 'Search' },
	{
		action: SidebarAction.MANAGE_MODELS,
		activeRouteId: ROUTES.MODELS,
		icon: MODEL_ICON,
		keys: SHORTCUT_MODELS,
		tooltip: 'Models'
	},
	{
		action: SidebarAction.SETTINGS,
		activeRouteId: ROUTES.SETTINGS,
		icon: Settings,
		keys: SHORTCUT_SETTINGS,
		tooltip: 'Settings'
	}
];

/** A light haptic tap's length where the browser vibrates (Android): a click, not a buzz. */
export const HAPTIC_TAP_MS = 8;
