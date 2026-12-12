import AppWindow from '@lucide/svelte/icons/app-window';
import Laptop from '@lucide/svelte/icons/laptop';
import { ToolEnvironment, ToolSource } from '#lib/enums/index.ts';
import type { Component } from 'svelte';

/** The group that holds the tools Llama Chat comes with, wherever they run. */
export const BUILT_IN_TOOLS_GROUP_KEY = 'built-in';
export const BUILT_IN_TOOLS_LABEL = 'Built-in';

/** `--ui-config` key: false starts the browser's tools off for a user who has not switched them. */
export const UI_SETTINGS_BROWSER_TOOLS_KEY = 'browserTools';

/**
 * Where the tools of a source run. A tool is built in when its source is here; the tools of
 * an MCP server and the ones written as JSON schema run elsewhere and have no environment.
 */
export const TOOL_SOURCE_ENVIRONMENT: Partial<Record<ToolSource, ToolEnvironment>> = {
	[ToolSource.BROWSER]: ToolEnvironment.BROWSER,
	[ToolSource.SERVER]: ToolEnvironment.COMPUTER
};

/** How an environment is shown, in the order the built-in tools are listed. */
export const TOOL_ENVIRONMENT_UI: Record<
	ToolEnvironment,
	{ description: string; icon: Component; label: string }
> = {
	[ToolEnvironment.BROWSER]: {
		description: 'Runs in this browser tab and reaches nothing outside it',
		icon: AppWindow,
		label: 'Browser'
	},
	[ToolEnvironment.COMPUTER]: {
		description: 'Reads and changes files and runs commands on the machine llama-server runs on',
		icon: Laptop,
		label: 'Computer'
	}
};
