export {
	BOX_BORDER,
	FILTER_TOGGLE_ITEM_CLASS,
	FILTER_TRIGGER_CLASS,
	ICON_CLASS_DEFAULT,
	INPUT_CLASSES,
	PANEL_CLOSE_MOBILE_CLASS
} from '@ggml-org/llama-ui/constants';
export {
	MODEL_BADGE_CLASS,
	MODEL_QUANT_BADGE_CLASS,
	MODEL_VARIANT_BADGE_CLASS
} from '@ggml-org/llama-ui/models';

export const CHAT_FORM_POPOVER_MAX_HEIGHT = 'max-h-80';

/** Shape of a chat tab, shared with the breadcrumb items next to the project tabs. */
export const TAB_SURFACE_CLASS =
	'flex h-8 items-center rounded-lg border text-body-sm whitespace-nowrap backdrop-blur-xl';

/** Tab surface at rest: invisible until hovered. */
export const TAB_SURFACE_IDLE_CLASS =
	'border-transparent hover:bg-primary/10 hover:border-border/10 hover:shadow-(--elevation-control)';

/** A round matte glass key (see GlassKey): white glass over the page, a faint hairline, and
 *  matte-key's blur and saturation with its small shadow, so what scrolls under it softens. */
export const GLASS_KEY_CLASS =
	'matte-key flex shrink-0 cursor-pointer items-center justify-center rounded-full border border-border/20 bg-(--surface-glass) text-accent-foreground outline-none transition-colors focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50';

/** Tab surface of the open tab. */
export const TAB_SURFACE_ACTIVE_CLASS =
	'matte-key bg-muted/60 border-border/10 text-accent-foreground hover:bg-primary/15';

/** The chat form's card: the input and its keys, without the row of controls under it. */
export const CHAT_FORM_INPUT_AREA_SELECTOR = '[data-slot="input-area"]';

/** Selects the focused chat-form input (either renderer) to restore focus after model actions. */
export const CHAT_INPUT_FOCUS_SELECTOR =
	'[data-slot="input-area"] textarea, [data-slot="input-area"] [contenteditable="true"]';

/** Search input of an open dropdown-menu, focused after the menu mounts. */
export const DROPDOWN_MENU_CONTENT_SEARCH_SELECTOR = '[data-slot="dropdown-menu-content"] input';

/**
 * Sticky offset of a model-list group heading under the dropdown's search block:
 * the search header exposes its height as `--dropdown-sticky-height`, and the
 * heading overlaps the header's bottom border, so the two stack without a gap.
 */
export const SELECTOR_GROUP_STICKY_OFFSET = 'top: calc(var(--dropdown-sticky-height, 0px) - 1px)';

/** A model's name in the selector's list, lighter than the section headings above it. */
export const MODELS_SELECTOR_NAME_CLASS = 'font-normal';

/** A family heading in the selector's list; on desktop it stands apart from the family above it. */
export const MODELS_SELECTOR_FAMILY_HEADING_CLASS =
	'flex items-center gap-2 px-2 py-1.5 select-none max-md:py-2.5 md:mt-1';

/** Column grid shared by every row of the models manager table. Below md the context,
 *  status and actions columns are dropped, so a phone gives the whole width to the
 *  model id and floats the row's last cell at the row's end. */
export const MODEL_ROW_GRID_CLASS =
	'grid grid-cols-[minmax(0,1fr)] items-center gap-3 md:grid-cols-[minmax(0,1fr)_11rem_3rem_4.5rem] md:gap-4';

/** Last cell of a row: its actions menu, or its fold control. A phone floats it at the
 *  row's end, inside the clearance the first cell leaves in front of it. */
export const MODEL_ROW_TRAILING_CELL_CLASS =
	'max-md:absolute max-md:top-1/2 max-md:right-3 max-md:-translate-y-1/2';

/** Small Tailwind size class for inline icons. */
export const ICON_CLASS_SM = 'size-icon-sm';

/** Extra-small Tailwind size class for inline icons. */
export const ICON_CLASS_XS = 'size-icon-xs';

/** The hover fill of a bare key, the sidebar's logo and rail keys: the card colour, by day and night. */
export const KEY_HOVER_FILL_CLASS = 'hover:bg-card! dark:hover:bg-muted-foreground/15!';

/** Lets a sidebar key answer the pointer over half the gap above and below it too, so keys stacked with that gap leave no dead strip between them. */
export const KEY_GAP_REACH_CLASS =
	'relative md:after:absolute md:after:inset-x-0 md:after:-inset-y-0.5';

/**
 * The model selector's trigger, a ghost button under the chat form: no fill and no blur at rest,
 * so it shows exactly the colour behind it. Its own layer from the start, so the blur on hover
 * does not move its text by a fraction of a pixel.
 */
export const MODEL_TRIGGER_CLEAR_CLASS = 'bg-transparent backdrop-blur-none transform-gpu';

/**
 * A new attachment in the chat form fades in once the form has grown for it: the delay is the form's height
 * transition, CHAT_FORM_HEIGHT_TRANSITION_MS.
 */
export const CHAT_FORM_ATTACHMENT_ENTER_CLASS =
	'motion-safe:[&_[data-attachment]>*]:animate-in motion-safe:[&_[data-attachment]>*]:fade-in-0 motion-safe:[&_[data-attachment]>*]:[animation-duration:200ms] motion-safe:[&_[data-attachment]>*]:[animation-delay:200ms] motion-safe:[&_[data-attachment]>*]:fill-mode-backwards';

/** The mic while it records: a see-through red, a little warmer than danger, with a brighter rim. */
export const RECORDING_MIC_CLASS =
	'[--recording:color-mix(in_oklab,var(--fill-danger)_85%,var(--fill-warning))] border border-[color-mix(in_oklab,var(--recording)_45%,transparent)]! bg-[color-mix(in_oklab,var(--recording)_16%,transparent)]! text-(--recording)! hover:bg-[color-mix(in_oklab,var(--recording)_22%,transparent)]!';

/** The dot inside the recording mic, fading in and out. */
export const RECORDING_DOT_CLASS =
	'size-3.5 fill-current stroke-none motion-safe:animate-pulse group-hover:hidden group-focus-visible:hidden';

/** The stop square that takes the dot's place while the pointer or the focus is on the mic. */
export const RECORDING_STOP_CLASS =
	'hidden size-3 fill-current stroke-none group-hover:block group-focus-visible:block';

/**
 * The small controls around the chat form (the model, folder, system message and background tasks
 * chips) on top of the `xs` button: one row's height, and text as large as the form's own.
 */
export const CHAT_FORM_CONTROL_TEXT_CLASS = 'h-6 py-0 text-body-sm font-normal';

/**
 * The surface of a key in the chat form, as the + button wears it: the page's own fill, lifted by
 * the key's edge and shadow. A phone's model selector takes it too, so the form's controls read as
 * one row of keys.
 */
export const CHAT_FORM_KEY_SURFACE_CLASS =
	'bg-background shadow-(--elevation-key) dark:bg-muted-foreground/15';

/**
 * Every model selector's trigger: chips at the end of a model id (params, quantization, a draft)
 * are 16px tall in a 24px button, so their edge sits 4px from the button's, not 8px. On desktop
 * the button's own padding does it, as a pull on the content would put the text between pixels
 * and make it jump when hover first blurs the button.
 */
export const MODEL_TRIGGER_PADDING_CLASS = 'md:pl-1.5 md:has-[[data-slot=model-id-badges]]:pr-1';

/** The same 4px edge on a phone's trigger, whose padding the key surface sets. */
export const MODEL_TRIGGER_CONTENT_CLASS = 'max-md:has-[[data-slot=model-id-badges]]:-mr-1';
