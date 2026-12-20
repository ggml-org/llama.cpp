/**
 * permissionsStore - Allowed tool permissions
 *
 * Owns the set of tools the user has permanently allowed, persisted to
 * localStorage. The agentic loop's permission gates consult it to run a
 * tool without prompting.
 */

import {
	ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY,
	TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { ToolPermissionMode } from '#lib/enums/index.ts';
import { browser } from '$app/env';
import { SvelteSet } from 'svelte/reactivity';

class PermissionsStore {
	private _mode = $state(ToolPermissionMode.AUTO);
	private _tools = $state(new SvelteSet<string>());

	/** When a tool call waits for the user's approval. */
	get mode(): ToolPermissionMode {
		return this._mode;
	}

	get tools(): ReadonlySet<string> {
		return this._tools;
	}

	allowTool(key: string): void {
		this._tools.add(key);
		this.persist();
	}

	allowTools(keys: string[]): void {
		for (const key of keys) this._tools.add(key);
		this.persist();
	}

	hasTool(key: string): boolean {
		return this._tools.has(key);
	}

	/**
	 * Load persisted permissions. Called by initStores() after migrations
	 * have run.
	 */
	initialize(): void {
		// browser-only init: skip on SSR to avoid localStorage side effects
		if (!browser) return;

		try {
			const mode = localStorage.getItem(TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY);

			if (Object.values(ToolPermissionMode).includes(mode as ToolPermissionMode)) {
				this._mode = mode as ToolPermissionMode;
			}

			const stored = localStorage.getItem(ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY);

			if (stored) {
				for (const name of JSON.parse(stored) as string[]) {
					if (typeof name === 'string') this._tools.add(name);
				}
			}
		} catch (err) {
			console.error(
				`Failed to load permissions from localStorage ("${ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY}"):`,
				err
			);
		}
	}

	revokeTool(key: string): void {
		this._tools.delete(key);
		this.persist();
	}

	/** Whether a call of the tool runs without asking, under the given mode. */
	runsWithoutAsking(key: string | null, mode: ToolPermissionMode = this._mode): boolean {
		if (mode === ToolPermissionMode.BYPASS) return true;

		if (mode === ToolPermissionMode.ASK) return false;

		return !!key && this.hasTool(key);
	}

	setMode(mode: ToolPermissionMode): void {
		this._mode = mode;

		try {
			localStorage.setItem(TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY, mode);
		} catch (err) {
			console.error(`Failed to persist ("${TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY}"):`, err);
		}
	}

	private persist(): void {
		try {
			localStorage.setItem(ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY, JSON.stringify([...this._tools]));
		} catch (err) {
			console.error(
				`Failed to persist to localStorage ("${ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY}"):`,
				err
			);
		}
	}
}

export const permissionsStore = new PermissionsStore();
