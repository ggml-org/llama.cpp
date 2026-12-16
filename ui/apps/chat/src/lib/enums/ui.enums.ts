export { ColorMode, MouseButton, PointerType, TooltipSide } from '@ggml-org/llama-ui/enums';

/**
 * ScrollCarousel arrow placement.
 */
export enum ScrollCarouselVariant {
	CENTER = 'center',
	TOP = 'top'
}

/**
 * Sidebar icon strip actions handled directly by the sidebar.
 */
export enum SidebarAction {
	MANAGE_MODELS = 'manage-models',
	MCP_SERVERS = 'mcp-servers',
	NEW_CHAT = 'new-chat',
	SEARCH = 'search',
	SETTINGS = 'settings'
}

/** How a desktop install's window shares its title bar with the page, which lays out its top by it. */
export enum TitlebarLayout {
	/** An install keeping the browser's title bar, though it could give it to the page. */
	BROWSER = 'browser',
	/** Chrome's overlay: its window buttons sit on opaque boxes, so the sidebar stays below the strip. */
	CHROME_OVERLAY = 'chrome-overlay',
	/** A native window's overlay: the sidebar runs up under the window buttons. */
	NATIVE_OVERLAY = 'native-overlay',
	/** A browser tab, a phone, or an install whose browser can't give the page the title bar. */
	NONE = 'none'
}

/** Kind of a sidebar conversation section, which can be dragged into another order. */
export enum SidebarSectionKind {
	GROUP = 'group',
	PINNED = 'pinned',
	RECENT = 'recent'
}

/**
 * MCP prompt display variant
 */
export enum McpPromptVariant {
	ATTACHMENT = 'attachment',
	MESSAGE = 'message'
}

/**
 * URL prefixes for protocol detection
 */
export enum UrlProtocol {
	DATA = 'data:',
	FILE = 'file:',
	HTTP = 'http:',
	HTTPS = 'https:',
	WEBSOCKET = 'ws:',
	WEBSOCKET_SECURE = 'wss:'
}

export enum HtmlInputType {
	FILE = 'file'
}

/**
 * Alert level that drives the context gauge dial color.
 */
export enum ColorLevel {
	CRITICAL = 'critical',
	NEUTRAL = 'neutral',
	OK = 'ok',
	WARNING = 'warning'
}

/**
 * Which menu an item's actions render in.
 */
export enum MenuKind {
	CONTEXT = 'context',
	DROPDOWN = 'dropdown'
}
