import type { Component, Snippet } from 'svelte';

/**
 * What an extension manages from Settings, e.g. the MCP servers: its page sits in the MCP
 * section, above the extension's switch.
 */
export interface SettingsAction {
	icon: Component<{ class?: string }>;
	/** Stable identity among the settings actions. */
	id: string;
	/** What the extension manages, as the page the MCP section shows. */
	/** `footer` is the host's own row, e.g. the extension's switch, drawn under the page's main view. */
	page: Component<{ footer?: Snippet }>;
	/** Name of the page. */
	title: string;
}
