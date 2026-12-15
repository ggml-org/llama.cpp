import type { Component, Snippet } from 'svelte';

/**
 * What an extension manages from Settings, e.g. the MCP servers: its page sits in the MCP
 * section, under the extension's switch.
 */
export interface SettingsAction {
	icon: Component<{ class?: string }>;
	/** Stable identity among the settings actions. */
	id: string;
	/** What the extension manages, as the page the MCP section shows. */
	/** `title` is the host's heading, drawn where the page wants it to scroll with its content. */
	page: Component<{ title?: Snippet }>;
	/** Name of the page. */
	title: string;
}
