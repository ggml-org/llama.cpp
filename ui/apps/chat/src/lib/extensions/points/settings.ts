import type { Component } from 'svelte';

/**
 * What an extension manages from Settings, e.g. the MCP servers: its page sits in the MCP
 * section, under the extension's switch.
 */
export interface SettingsAction {
	icon: Component<{ class?: string }>;
	/** Stable identity among the settings actions. */
	id: string;
	/** What the extension manages, as the page the MCP section shows. */
	page: Component;
	/** Name of the page. */
	title: string;
}
