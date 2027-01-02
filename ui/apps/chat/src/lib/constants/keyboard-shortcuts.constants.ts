// Key combinations shown in shortcut hints; `KeyboardShortcutInfo` renders 'shift' and 'cmd' as symbols.

export const SHORTCUT_NEW_CHAT = ['shift', 'cmd', 'o'];
export const SHORTCUT_SEARCH = ['cmd', 'k'];
export const SHORTCUT_MODELS = ['shift', 'cmd', 'm'];
export const SHORTCUT_SETTINGS = ['cmd', ','];
export const SHORTCUT_EDIT_CONVERSATION = ['shift', 'cmd', 'e'];
export const SHORTCUT_EXPORT_CONVERSATION = ['shift', 'cmd', 's'];
export const SHORTCUT_DELETE_CONVERSATION = ['shift', 'cmd', 'd'];
export const SHORTCUT_CLOSE_TAB = ['shift', 'cmd', 'x'];

/** An element that takes typed text and is not a form control: a contenteditable host. */
export const EDITING_HOST_SELECTOR = '[contenteditable]:not([contenteditable="false"])';

/** `<input>` types whose value the text selection keys move through. */
export const TEXT_INPUT_TYPES = ['email', 'password', 'search', 'tel', 'text', 'url'];

/** `KeyboardEvent.key` of the modifier keys, which don't end a run of conversation switches. */
export const MODIFIER_KEYS = ['Alt', 'Control', 'Meta', 'Shift'];
