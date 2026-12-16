/**
 * uiStore - Shared UI/layout state
 *
 * Holds cross-component UI state that does not belong to a single component
 * (e.g. the desktop sidebar's expanded/collapsed state, which the sidebar
 * controls and the chat tab bar reacts to).
 */
import {
	ROUTES,
	SETTINGS_KEYS,
	SIDEBAR_COLLAPSED_SECTIONS_LOCALSTORAGE_KEY,
	SIDEBAR_EXPANDED_LOCALSTORAGE_KEY,
	SIDEBAR_MAX_WIDTH,
	SIDEBAR_MIN_WIDTH,
	SIDEBAR_ROW_FADE_MS,
	SIDEBAR_SECTION_ORDER_LOCALSTORAGE_KEY,
	SIDEBAR_WIDTH_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { SidebarAction, ToolSource } from '#lib/enums/index.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { isHuggingFaceHubOn } from '#lib/stores/huggingface.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { Group } from '#lib/types/groups.js';
import { remToPx } from '#lib/utils/css.ts';
import { goto } from '#lib/utils/navigation.ts';
import { browser } from '$app/env';
import { resolve } from '$app/paths';
import { page } from '$app/state';
import type { ResolvedPathname } from '$app/types';
import { SvelteSet } from 'svelte/reactivity';

interface ConversationShareOptions {
	conversationId: string;
	/** The message a share can end at, when it was started from one. */
	messageId?: string;
}

interface GroupDialogOptions {
	/** Group to rename; without it the dialog creates a new one. */
	groupId?: string;
	/** Called with the new group after the dialog creates one. */
	onCreate?: (group: Group) => void;
}

interface GroupPickerOptions {
	/** Group ticked in the list: the one the chat is in. */
	currentGroupId?: string | null;
	onSelect: (groupId: string) => void;
}

/** Sidebar sections the user folded, read once on load. */
function loadCollapsedSidebarSections(): SvelteSet<string> {
	if (!browser) return new SvelteSet<string>();

	try {
		const raw = localStorage.getItem(SIDEBAR_COLLAPSED_SECTIONS_LOCALSTORAGE_KEY);
		const parsed = raw ? (JSON.parse(raw) as unknown) : null;

		return new SvelteSet(
			Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === 'string') : []
		);
	} catch {
		return new SvelteSet<string>();
	}
}

/** Section order the user dragged into place, read once on load. */
function loadSidebarSectionOrder(): string[] {
	if (!browser) return [];

	try {
		const parsed = JSON.parse(localStorage.getItem(SIDEBAR_SECTION_ORDER_LOCALSTORAGE_KEY) ?? '[]');

		return Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === 'string') : [];
	} catch {
		return [];
	}
}

class UiStore {
	/** Sidebar conversation sections the user folded, kept across reloads. */
	collapsedSidebarSections = loadCollapsedSidebarSections();
	/** Set when a flow outside the chat wants the composer focused once it can take it. */
	composerFocusRequested = $state(false);

	/** Conversation the archive dialog asks about, `null` while closed. */
	conversationArchiveId = $state<string | null>(null);

	/** Conversation the delete dialog asks about, `null` while closed. */
	conversationDeleteId = $state<string | null>(null);

	/** Conversation the rename dialog edits, `null` while closed. */
	conversationRenameId = $state<string | null>(null);

	/** The share the share dialog is open for, `null` while closed. */
	conversationShare = $state<ConversationShareOptions | null>(null);

	/** A `?q=` link's prompt until its conversation shows it, so the page opens on that conversation. */
	deepLinkPrompt = $state<string | null>(null);

	/** Repo the Discover dialog selects when it opens, set by a model row. */
	discoverModelFocus = $state<string | null>(null);

	/** Open state of the Discover dialog. */
	discoverModelsOpen = $state(false);
	/** Sidebar sections showing all their chats past the preview, for this session. */
	expandedSidebarSections = new SvelteSet<string>();

	/** Open state of the group dialog, `null` while closed. */
	groupDialog = $state<GroupDialogOptions | null>(null);

	/** Open state of the group picker, a phone's stand-in for the group submenus. */
	groupPicker = $state<GroupPickerOptions | null>(null);

	/** Whether the main chat form is expanded into its large editor. */
	isComposerExpanded = $state(false);

	/** Set while the user drags the sidebar edge, so width transitions can step aside. */
	isSidebarResizing = $state(false);

	/** Open state of the MCP servers dialog. */
	mcpServersOpen = $state(false);

	/** Model the details drawer shows, a qualified id or a raw model name. */
	modelDetailsFocus = $state<string | null>(null);

	/** Route the models page returns to: the last page visited before it. */
	modelsReturnRoute: ResolvedPathname = resolve(ROUTES.START);
	/** Bumped to close every open models selector; a counter, so no selector has to reset it. */
	modelsSelectorCloseSignal = $state(0);
	settingsSectionRequest = $state<string | null>(null);
	/** Section ids in the order the user dragged them into, kept across reloads. */
	sidebarSectionOrder = $state<string[]>(loadSidebarSectionOrder());
	/** Expanded desktop sidebar width in px; null keeps the stylesheet default. */
	sidebarWidth = $state<number | null>(this.loadSidebarWidth());

	#isSidebarExpanded = $state(this.loadSidebarExpanded());

	/** The section whose "Show more" was just pressed, while the rows it reveals fade in. */
	private revealedSidebarSection = $state<string | null>(null);
	private revealTimer: ReturnType<typeof setTimeout> | undefined;

	/**
	 * Whether Discover is available: the Hugging Face Hub API finds the models on the Hub, and the
	 * models manager is where they are downloaded and loaded. Every Discover entry point hides
	 * without both.
	 */
	get isDiscoverEnabled(): boolean {
		return isHuggingFaceHubOn() && this.isModelsManagerShown;
	}

	/** Whether the model details drawer is open. */
	get isModelDetailsOpen(): boolean {
		return this.modelDetailsFocus !== null;
	}

	/**
	 * Whether the models manager has its entry points: Models in the sidebar, "Manage models"
	 * in the selector, its shortcut. Off by default, for the same reason as MCP: the selector
	 * already picks and loads models. The page itself stays reachable by its URL.
	 */
	get isModelsManagerShown(): boolean {
		return Boolean(settingsStore.getConfig(SETTINGS_KEYS.SHOW_MODELS_MANAGER));
	}

	/** Whether the models manager route is the current page. */
	get isModelsPageOpen(): boolean {
		return page.route.id === ROUTES.MODELS;
	}

	/** Whether the desktop sidebar is expanded (open); remembered across reloads on desktop. */
	get isSidebarExpanded(): boolean {
		return this.#isSidebarExpanded;
	}

	set isSidebarExpanded(expanded: boolean) {
		this.#isSidebarExpanded = expanded;

		// a phone opens the sidebar as an overlay, which is no layout to restore
		if (!browser || deviceStore.isMobile) return;

		localStorage.setItem(SIDEBAR_EXPANDED_LOCALSTORAGE_KEY, String(expanded));
	}

	/** Close the model details drawer. */
	closeModelDetails(): void {
		this.modelDetailsFocus = null;
	}

	/** Leave the models page for the route it was opened from. */
	async closeModelsManager(): Promise<void> {
		if (!this.isModelsPageOpen) return;

		await goto(this.modelsReturnRoute);
	}

	/** Close any open models selector. */
	closeModelsSelector(): void {
		this.modelsSelectorCloseSignal++;
	}

	/** Drop a removed section, e.g. a deleted group's, from the remembered order and folds. */
	forgetSidebarSection(id: string): void {
		this.expandedSidebarSections.delete(id);

		if (this.sidebarSectionOrder.includes(id)) {
			this.setSidebarSectionOrder(this.sidebarSectionOrder.filter((sectionId) => sectionId !== id));
		}

		if (this.collapsedSidebarSections.has(id)) this.toggleSidebarSection(id);
	}

	/** Whether a sidebar action shows: Models waits behind its setting. */
	isSidebarActionShown(action: SidebarAction | undefined): boolean {
		if (action === SidebarAction.MANAGE_MODELS) return this.isModelsManagerShown;

		// the MCP servers wait behind Enable MCP, on any llama-server
		if (action === SidebarAction.MCP_SERVERS) return toolsStore.isSourceEnabled(ToolSource.MCP);

		return true;
	}

	isSidebarSectionExpanded(id: string): boolean {
		return this.expandedSidebarSections.has(id);
	}

	isSidebarSectionOpen(id: string): boolean {
		return !this.collapsedSidebarSections.has(id);
	}

	/** Ask to file a conversation away, from any of its menus. */
	openConversationArchive(conversationId: string): void {
		this.conversationArchiveId = conversationId;
	}

	/** Ask to delete a conversation, from any of its menus. */
	openConversationDelete(conversationId: string): void {
		this.conversationDeleteId = conversationId;
	}

	/** Rename a conversation, from any of its menus. */
	openConversationRename(conversationId: string): void {
		this.conversationRenameId = conversationId;
	}

	/** Share a conversation to Hugging Face, from any of its menus or from a message. */
	openConversationShare(options: ConversationShareOptions): void {
		this.conversationShare = options;
	}

	/** Open the group dialog to create a group, or to rename `groupId`. */
	openGroupDialog(options: GroupDialogOptions = {}): void {
		this.groupDialog = options;
	}

	/** Open the group picker, which calls `onSelect` with the picked group. */
	openGroupPicker(options: GroupPickerOptions): void {
		this.groupPicker = options;
	}

	/** Open the MCP servers dialog. */
	openMcpServers(): void {
		this.mcpServersOpen = true;
	}

	/** Open the model details drawer over the current page, without leaving it. */
	openModelDetails(focus: string): void {
		this.modelDetailsFocus = focus;
	}

	/** Open the Discover dialog, focused on one repo; a no-op while Discover is off. */
	openModelsDiscover(focus?: string): void {
		if (!this.isDiscoverEnabled) return;

		this.discoverModelFocus = focus ?? null;
		this.discoverModelsOpen = true;
	}

	/** Navigate to the models manager; a no-op while it is hidden. */
	openModelsManager(): void {
		if (!this.isModelsManagerShown || this.isModelsPageOpen) return;

		void goto(resolve(ROUTES.MODELS));
	}

	/** Asks for the settings dialog open on a section; the sidebar, which owns the dialog, takes it. */
	openSettingsSection(slug: string): void {
		this.settingsSectionRequest = slug;
	}

	/**
	 * Puts sections in the order the user gave them. One never moved, such as a
	 * section that was empty until now, keeps its default place: right before the next section in
	 * the default order that was.
	 */
	orderSidebarSections<T extends { id: string }>(sections: T[]): T[] {
		const keys: number[] = [];

		// past every known rank, so trailing unplaced sections stay last
		let following = this.sidebarSectionOrder.length;

		for (let index = sections.length - 1; index >= 0; index--) {
			const known = this.sidebarSectionOrder.indexOf(sections[index].id);

			if (known === -1) {
				keys[index] = following - 0.5;
			} else {
				following = known;
				keys[index] = known;
			}
		}

		// a stable sort keeps unplaced neighbours in their default order
		return sections
			.map((section, index) => ({ key: keys[index], section }))
			.sort((a, b) => a.key - b.key)
			.map(({ section }) => section);
	}

	/** Remember the current route as the models page's way back, unless it is that page. */
	rememberModelsReturnRoute(): void {
		if (this.isModelsPageOpen) return;

		// with the hash router, the page's hash is its resolved URL
		this.modelsReturnRoute = (page.url.hash as ResolvedPathname) || resolve(ROUTES.START);
	}
	/** Ask the composer to take focus, e.g. after a dialog closes onto the chat. */
	requestComposerFocus(): void {
		this.composerFocusRequested = true;
	}

	/**
	 * Remembers the order the user dragged the sections into.
	 *
	 * @param ids - The sections as the sidebar shows them now
	 */
	setSidebarSectionOrder(ids: string[]): void {
		// sections not shown right now (an empty Pinned) keep their place
		this.sidebarSectionOrder = [
			...ids,
			...this.sidebarSectionOrder.filter((id) => !ids.includes(id))
		];

		try {
			localStorage.setItem(
				SIDEBAR_SECTION_ORDER_LOCALSTORAGE_KEY,
				JSON.stringify(this.sidebarSectionOrder)
			);
		} catch {
			// the order still applies for this session
		}
	}

	/** Set the expanded sidebar width in px, or null to go back to the default. */
	setSidebarWidth(width: number | null): void {
		this.sidebarWidth = width;

		if (!browser) return;

		if (width === null) {
			localStorage.removeItem(SIDEBAR_WIDTH_LOCALSTORAGE_KEY);
		} else {
			localStorage.setItem(SIDEBAR_WIDTH_LOCALSTORAGE_KEY, String(width));
		}
	}

	/** How a sidebar chat row comes and goes: a fade in, for the section whose "Show more" was just pressed; otherwise at once. */
	sidebarRowTransition(sectionId: string): { duration: number } {
		return { duration: this.revealedSidebarSection === sectionId ? SIDEBAR_ROW_FADE_MS : 0 };
	}

	/** Fold or unfold a sidebar conversation section and remember it. */
	toggleSidebarSection(id: string): void {
		if (this.collapsedSidebarSections.has(id)) {
			this.collapsedSidebarSections.delete(id);
		} else {
			this.collapsedSidebarSections.add(id);
		}

		try {
			localStorage.setItem(
				SIDEBAR_COLLAPSED_SECTIONS_LOCALSTORAGE_KEY,
				JSON.stringify([...this.collapsedSidebarSections])
			);
		} catch {
			// the fold still applies for this session
		}
	}

	/** Show all of a sidebar section's chats, or only its first ones again. */
	toggleSidebarSectionExpanded(id: string): void {
		if (this.expandedSidebarSections.has(id)) {
			this.expandedSidebarSections.delete(id);
			this.revealedSidebarSection = null;

			return;
		}

		this.expandedSidebarSections.add(id);
		this.revealedSidebarSection = id;
		clearTimeout(this.revealTimer);
		this.revealTimer = setTimeout(() => (this.revealedSidebarSection = null), SIDEBAR_ROW_FADE_MS);
	}

	private loadSidebarExpanded(): boolean {
		if (!browser || deviceStore.isMobile) return false;

		const saved = localStorage.getItem(SIDEBAR_EXPANDED_LOCALSTORAGE_KEY);

		// an installed desktop app opens with its sidebar shown until the user closes it
		if (saved === null) return deviceStore.isDesktopWebApp;

		return saved === 'true';
	}

	private loadSidebarWidth(): number | null {
		if (!browser) return null;

		const width = Number(localStorage.getItem(SIDEBAR_WIDTH_LOCALSTORAGE_KEY));

		if (!Number.isFinite(width) || width <= 0) return null;

		// a width saved under older bounds is pulled back inside the current ones
		const clamped = Math.min(
			remToPx(SIDEBAR_MAX_WIDTH),
			Math.max(remToPx(SIDEBAR_MIN_WIDTH), width)
		);

		return Math.round(clamped);
	}
}

export const uiStore = new UiStore();
