export enum ColorMode {
	DARK = 'dark',
	LIGHT = 'light',
	SYSTEM = 'system'
}

// From ui/apps/chat's src/lib/enums/ui.enums.ts: the enums the package's components use.
export enum TooltipSide {
	BOTTOM = 'bottom',
	LEFT = 'left',
	RIGHT = 'right',
	TOP = 'top'
}

/** Keyboard key names for event handling (KeyboardEvent.key / .code). */
export enum KeyboardKey {
	ARROW_DOWN = 'ArrowDown',
	ARROW_LEFT = 'ArrowLeft',
	ARROW_RIGHT = 'ArrowRight',
	ARROW_UP = 'ArrowUp',
	B_LOWER = 'b',
	BRACKET_LEFT = 'BracketLeft',
	BRACKET_RIGHT = 'BracketRight',
	COMMA = ',',
	D_LOWER = 'd',
	D_UPPER = 'D',
	E_UPPER = 'E',
	END = 'End',
	ENTER = 'Enter',
	ESCAPE = 'Escape',
	HOME = 'Home',
	K_LOWER = 'k',
	M_LOWER = 'm',
	M_UPPER = 'M',
	O_LOWER = 'o',
	O_UPPER = 'O',
	PAGE_UP = 'PageUp',
	SPACE = ' ',
	TAB = 'Tab',
	W_LOWER = 'w',
	X_LOWER = 'x',
	X_UPPER = 'X'
}

/** Mouse buttons a pointer event reports (MouseEvent.button). */
export enum MouseButton {
	PRIMARY = 0
}

/** What a pointer event comes from (PointerEvent.pointerType). */
export enum PointerType {
	MOUSE = 'mouse',
	PEN = 'pen',
	TOUCH = 'touch'
}
