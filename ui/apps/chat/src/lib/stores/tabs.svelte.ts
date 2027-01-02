/**
 * tabsStore - Reactive State Store for Browser-Style Conversation Tabs
 *
 * Tracks which conversations and the new-chat screen are open as tabs in the
 * chat layout, in order. Conversation tabs hold the conversation id; the
 * new-chat tab of the bare `#/` route is the `NEW_CHAT_TAB_ID` sentinel.
 *
 * Tabs open like in a browser: a plain navigation shows the new target in
 * the current tab, and only `openInNewTab()` adds a tab.
 *
 * **Architecture & Relationships:**
 * - **conversationsStore**: owns conversation data; calls `removeTabs()` /
 *   `closeConversation()` when conversations are deleted. This store never
 *   imports it, so there is no circular dependency - tab names are resolved
 *   by the ChatTabs component from conversationsStore.
 * - Tab order persists to localStorage and is pruned against the loaded
 *   conversation list on init. The new-chat tab is kept across reloads.
 */
import { agentMode } from './agent-mode.svelte.ts';
import {
	CONVERSATION_TABS_LOCALSTORAGE_KEY,
	NEW_CHAT_TAB_ID,
	ROUTES
} from '#lib/constants/index.ts';
import { RouterService } from '#lib/services/router.service.ts';
import type { TabView } from '#lib/utils/chat-tabs.ts';
import { goto } from '#lib/utils/navigation.ts';
import { browser } from '$app/env';
import { resolve } from '$app/paths';
import type { ResolvedPathname } from '$app/types';
import { untrack } from 'svelte';

export class TabsStore {
	/** Ordered tab ids: conversation ids and the `NEW_CHAT_TAB_ID` sentinel */
	openTabs = $state<string[]>([]);

	/** Target of the last route the chat layout reported, the tab a plain navigation reuses */
	private current: string | null = null;

	/** False until init() has read the persisted tabs; save() is a no-op before that */
	private initialized = false;

	/** Whether the route is still on `current`, false once a page without a tab took over */
	private onTab = false;

	/** Route synced before init, applied once the persisted tabs are loaded */
	private pendingTarget: string | null = null;

	private get storageKey() {
		return agentMode.server
			? `${CONVERSATION_TABS_LOCALSTORAGE_KEY}:${agentMode.key}`
			: CONVERSATION_TABS_LOCALSTORAGE_KEY;
	}

	/** Navigate to a tab (the new-chat sentinel maps to the bare `#/` route) */
	async activate(id: string): Promise<void> {
		await goto(this.hrefFor(id));
	}

	/** Remove all tabs (e.g. after deleting all conversations) */
	clear(): void {
		this.openTabs = [];
		this.current = null;
		this.save();
	}

	/**
	 * Close a tab. When it belongs to the active route, navigate to the left
	 * neighbor (or the right one when the closed tab was leftmost) among the
	 * tabs the view shows, falling back to the view's start when none remain.
	 * @param id - Tab id to close
	 * @param isActive - Whether the tab is the current route
	 * @param view - Visible tabs and their links; all tabs when omitted
	 */
	async close(
		id: string,
		isActive: boolean,
		view: Pick<TabView, 'fallbackHref' | 'hrefFor' | 'ids'> = {
			fallbackHref: resolve(ROUTES.START),
			hrefFor: (tabId) => this.hrefFor(tabId),
			ids: this.openTabs
		}
	): Promise<void> {
		const idx = view.ids.indexOf(id);

		if (!this.openTabs.includes(id)) {
			// tab not tracked (e.g. Conversation tabs are off); still leave the
			// closed route for the view's start
			if (isActive) await goto(view.fallbackHref);

			return;
		}

		this.openTabs = this.openTabs.filter((tabId) => tabId !== id);
		this.save();

		if (!isActive) return;

		const visible = view.ids.filter((tabId) => tabId !== id);
		const next = (idx > 0 ? visible[idx - 1] : visible[0]) ?? null;

		await goto(next ? view.hrefFor(next) : view.fallbackHref);
	}

	/** Close the tab of the conversation open in the route, e.g. after deleting it */
	async closeConversation(id: string): Promise<void> {
		await this.close(id, true);
	}

	/**
	 * Close several tabs at once, e.g. the others or the ones to the right of
	 * a tab. When the active tab is among them, navigate to `keepId`, the tab
	 * the action was taken on.
	 * @param ids - Tab ids to close
	 * @param keepId - Tab that stays open
	 * @param activeId - Tab of the current route, if any
	 * @param view - Links of the tabs the view shows; all tabs when omitted
	 */
	async closeMany(
		ids: string[],
		keepId: string,
		activeId: string | null,
		view: Pick<TabView, 'hrefFor'> = { hrefFor: (tabId) => this.hrefFor(tabId) }
	): Promise<void> {
		this.removeTabs(ids);

		if (activeId && ids.includes(activeId)) await goto(view.hrefFor(keepId));
	}

	hrefFor(id: string): ResolvedPathname {
		return id === NEW_CHAT_TAB_ID ? resolve(ROUTES.START) : RouterService.chat(id);
	}

	/**
	 * Load persisted tabs, dropping conversation ids that no longer exist,
	 * then apply the route synced while loading.
	 * Called once from initStores() after conversations are loaded.
	 * @param validIds - Ids of conversations present in the database
	 */
	init(validIds: string[]): void {
		if (!browser) return;

		// the new-chat sentinel is a pseudo-tab, not a conversation, but it is
		// still kept so a reload on `#/` does not drop the tab the user is on
		this.openTabs = this.load().filter((id) => id === NEW_CHAT_TAB_ID || validIds.includes(id));
		this.initialized = true;
		this.save();

		if (this.pendingTarget) {
			this.syncWithRoute(this.pendingTarget);
			this.pendingTarget = null;
		}
	}

	/** The route left the tabs for a page without one, e.g. Settings. Called when the chat layout goes away. */
	leaveTabs(): void {
		this.onTab = false;
	}

	/**
	 * Add a tab at the end. Without `activate` the tab opens in the
	 * background, like a middle-click in a browser.
	 * @param id - What the new tab shows
	 * @param options.activate - Also navigate to the tab
	 */
	async openInNewTab(id: string, { activate = false } = {}): Promise<void> {
		if (!this.openTabs.includes(id)) {
			this.openTabs = [...this.openTabs, id];
			this.save();
		}

		if (activate) await this.activate(id);
	}

	/**
	 * Remove tabs without navigating. Used when conversations are deleted
	 * while some other conversation stays open.
	 * @param ids - Tab ids to drop
	 */
	removeTabs(ids: string[]): void {
		const next = this.openTabs.filter((id) => !ids.includes(id));

		if (next.length !== this.openTabs.length) {
			this.openTabs = next;
			this.save();
		}
	}

	/**
	 * Sync the tab strip with the route. Called from the chat layout on every
	 * navigation. A target already open activates its tab, and closes the
	 * new-chat tab it was reached from; otherwise the tab of the previous
	 * route now shows it, and only a navigation from a page without a tab
	 * adds one.
	 * @param target - Conversation id or `NEW_CHAT_TAB_ID`
	 */
	syncWithRoute(target: string): void {
		// untrack: callers invoke this from an effect keyed on the route, and
		// reading openTabs here would subscribe that effect to openTabs too -
		// closing the active tab would then re-run the effect and re-add the tab
		untrack(() => {
			if (!this.initialized) {
				this.pendingTarget = target;

				return;
			}

			const previous = this.current;
			const cameFromTab = this.onTab;

			this.current = target;
			this.onTab = true;

			if (this.openTabs.includes(target)) {
				// a new chat left for a tab already open has nothing to keep: its draft is restored with the next one
				if (cameFromTab && previous === NEW_CHAT_TAB_ID) this.removeTabs([NEW_CHAT_TAB_ID]);

				return;
			}

			const idx = previous ? this.openTabs.indexOf(previous) : -1;

			this.openTabs =
				idx === -1
					? [...this.openTabs, target]
					: this.openTabs.map((id, i) => (i === idx ? target : id));
			this.save();
		});
	}

	private load(): string[] {
		try {
			const raw = localStorage.getItem(this.storageKey);
			const parsed: unknown = raw ? JSON.parse(raw) : [];

			return Array.isArray(parsed) ? parsed.filter((id) => typeof id === 'string') : [];
		} catch {
			return [];
		}
	}

	private save(): void {
		// never write before init has read the persisted tabs, or an early
		// write would clobber them
		if (!browser || !this.initialized) return;

		localStorage.setItem(this.storageKey, JSON.stringify(this.openTabs));
	}
}

export const tabsStore = new TabsStore();
