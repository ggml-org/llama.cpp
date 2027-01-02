/**
 * ConversationPreferences - Per-chat options with global fallback
 *
 * Owns the options that resolve per conversation: the tool policy (disabled
 * categories and tool keys), reasoning effort, and the working directory.
 * Tool picks made on the empty new-chat screen edit the global defaults
 * directly (they seed every newly created conversation); cwd and reasoning
 * effort are buffered as pending state and threaded into the next created
 * conversation by the host.
 * Created and owned by conversationsStore; the host owns the conversation
 * rows these options persist onto.
 */

import {
	DEFAULT_REASONING_EFFORT,
	REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { MessageRole, ReasoningEffort, ToolPermissionMode, ToolSource } from '#lib/enums/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { permissionsStore } from '#lib/stores/permissions.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type {
	DatabaseConversation,
	DatabaseMessage,
	ToolEntry,
	ToolGroup
} from '#lib/types/index.ts';

/** Load reasoning effort default from localStorage, Medium unless the user chose another level */
function loadReasoningEffortDefault(): ReasoningEffort {
	if (typeof globalThis.localStorage === 'undefined') return DEFAULT_REASONING_EFFORT;

	try {
		const raw = localStorage.getItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY);

		return (raw as ReasoningEffort) || DEFAULT_REASONING_EFFORT;
	} catch {
		return DEFAULT_REASONING_EFFORT;
	}
}

/** Persist reasoning effort default to localStorage */
function saveReasoningEffortDefault(effort: ReasoningEffort): void {
	if (typeof globalThis.localStorage === 'undefined') return;

	localStorage.setItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, effort);
}

/**
 * The slice of conversationsStore the preferences read and write. Kept narrow
 * on purpose so they cannot reach around the host's full surface;
 * conversationsStore implements this structurally.
 */
export interface ConversationsPreferencesHost {
	activeConversation: DatabaseConversation | null;
	activeMessages: DatabaseMessage[];
	conversations: DatabaseConversation[];
	applyConversationUpdate(id: string, updates: Partial<DatabaseConversation>): void;
}

/**
 * Effective disabled tool keys: the active conversation row, or the global
 * defaults when there is no conversation. An existing row with an unset
 * field has an empty policy, not a fallback to defaults.
 */
function buildDisabledTools(conv: DatabaseConversation | null): Set<string> {
	return new Set(conv ? (conv.disabledTools ?? []) : [...toolsStore.disabledTools]);
}

/**
 * Effective disabled tool categories: the active conversation row, or the
 * global defaults when there is no conversation. An existing row with an
 * unset field has an empty policy, not a fallback to defaults.
 */
function buildDisabledToolCategories(conv: DatabaseConversation | null): Set<ToolSource> {
	return new Set(
		conv ? (conv.disabledToolCategories ?? []) : [...toolsStore.disabledToolCategories]
	);
}

export class ConversationPreferences {
	/**
	 * Working directory picked on the empty new-chat screen, before any
	 * conversation exists. Consumed by `chatStore.sendMessage()`, which
	 * records it into chat history as a synthetic message on first send.
	 * Cleared by `loadConversation` and `clearActiveConversation` so a
	 * stale pick can't bleed onto an unrelated chat.
	 */
	pendingCwd = $state<string | null>(null);

	/**
	 * Group the chat about to start goes into, picked before any conversation
	 * exists. Consumed by `createConversation()` so the first send lands in
	 * that group. Unlike `pendingCwd` it outlives `resetPending()`, so leaving
	 * the new-chat tab and coming back keeps it; `openNewChat()` clears it.
	 */
	pendingGroupId = $state<string | null>(null);

	/** Global (non-conversation-specific) reasoning effort default */
	pendingReasoningEffort = $state<ReasoningEffort>(loadReasoningEffortDefault());

	/** Tool changes waiting for the user to accept a full re-prefill, applied in order. */
	pendingToolChanges = $state<Array<() => Promise<void>>>([]);

	// Tool Policy

	// accepted for this conversation until its next message
	private toolChangeAccepted: { conversationId: string; messageCount: number } | null = null;

	private get _disabledToolCategories(): Set<ToolSource> {
		return buildDisabledToolCategories(this.host.activeConversation);
	}

	// getters, not $derived fields: lazy evaluation keeps them off the class
	// field initialization order (host is assigned by the constructor), and
	// reads of the underlying $state stay tracked in reactive contexts
	private get _disabledTools(): Set<string> {
		return buildDisabledTools(this.host.activeConversation);
	}

	/** llama-server's own tools are served and on in a conversation, by default the active one. */
	areServerToolsOn(conversation = this.host.activeConversation): boolean {
		return (
			toolsStore.serverTools.length > 0 &&
			!buildDisabledToolCategories(conversation).has(ToolSource.SERVER)
		);
	}

	cancelToolChanges(): void {
		this.pendingToolChanges = [];
	}

	async confirmToolChanges(): Promise<void> {
		const changes = this.pendingToolChanges;

		this.pendingToolChanges = [];

		if (this.host.activeConversation) {
			this.toolChangeAccepted = {
				conversationId: this.host.activeConversation.id,
				messageCount: this.host.activeMessages.length
			};
		}

		for (const apply of changes) await apply();
	}

	constructor(private host: ConversationsPreferencesHost) {}

	/** Effective disabled tool categories for the current context, captured at flow start. */
	getDisabledToolCategories(): ToolSource[] {
		return [...this._disabledToolCategories];
	}

	/** Effective disabled tool keys for the current context, captured at flow start. */
	getDisabledTools(): string[] {
		return [...this._disabledTools];
	}

	/**
	 * Gets the effective reasoning effort for the active conversation.
	 * Returns the conversation override if set, otherwise the global default.
	 * DEFAULT means no override is sent and the server decides.
	 */
	getReasoningEffort(): ReasoningEffort {
		if (this.host.activeConversation) {
			if (this.host.activeConversation.reasoningEffort !== undefined) {
				return this.host.activeConversation.reasoningEffort;
			}

			// conversations created before the tri-state store an explicit
			// opt-out only as thinkingEnabled = false
			if (this.host.activeConversation.thinkingEnabled === false) {
				return ReasoningEffort.OFF;
			}
		}

		return this.pendingReasoningEffort;
	}

	/** Defaults snapshot for seeding a newly created conversation. */
	getToolPolicySnapshot(): { disabledTools?: string[]; disabledToolCategories?: ToolSource[] } {
		const disabledTools = [...toolsStore.disabledTools];
		const disabledToolCategories = [...toolsStore.disabledToolCategories];

		return {
			disabledToolCategories: disabledToolCategories.length ? disabledToolCategories : undefined,
			disabledTools: disabledTools.length ? disabledTools : undefined
		};
	}

	hasEnabledCwdTools(): boolean {
		return toolsStore.hasEnabledCwdTools(this._disabledTools, this._disabledToolCategories);
	}

	isCategoryEnabled(source: ToolSource): boolean {
		return !this._disabledToolCategories.has(source);
	}

	/** Group checkbox state: the category flag, or the group key for a group with an id. */
	isGroupChecked(group: ToolGroup): boolean {
		return group.serverId
			? this.isServerToolsEnabled(group.serverId, group.source)
			: this.isCategoryEnabled(group.source);
	}

	/**
	 * State of a tool group with an id: one key disables all of the group's
	 * tools. The source defaults to MCP, whose groups are its servers.
	 */
	isServerToolsEnabled(serverId: string, source: ToolSource = ToolSource.MCP): boolean {
		return this.isToolEnabled(toolsStore.getGroupKey(source, serverId));
	}

	/** Effective state: own key, group key, and category all on. */
	isToolActive(entry: ToolEntry): boolean {
		return toolsStore.isEntryEnabled(entry, this._disabledTools, this._disabledToolCategories);
	}

	/** Own-level state: the tool key itself, ignoring category and group. */
	isToolEnabled(key: string): boolean {
		return !this._disabledTools.has(key);
	}

	/** True when a parent level (category or group) disables this entry. */
	isToolParentDisabled(entry: ToolEntry): boolean {
		if (!this.isCategoryEnabled(entry.source)) return true;

		return !!entry.serverId && !this.isServerToolsEnabled(entry.serverId, entry.source);
	}

	/**
	 * The permission mode in force in a conversation, the active one by default: the one picked
	 * while llama-server's own tools are on, Auto otherwise, so the MCP servers alone always ask as
	 * before.
	 */
	permissionMode(conversation = this.host.activeConversation): ToolPermissionMode {
		return this.areServerToolsOn(conversation) ? permissionsStore.mode : ToolPermissionMode.AUTO;
	}

	/** Reload persisted defaults, e.g. when the active conversation is cleared. */
	resetPending(): void {
		this.pendingReasoningEffort = loadReasoningEffortDefault();
		this.pendingCwd = null;
	}

	/**
	 * Sets the working directory for the active conversation. Pass `null` or
	 * an empty string to clear it, which restores the picker's empty state.
	 *
	 * On the empty new-chat screen (no active conversation yet), the value
	 * is buffered into `pendingCwd` so the user can pick before
	 * sending the first message; `createConversation()` consumes it.
	 *
	 * @param value - Absolute server-side path to the working directory, or null to clear
	 */
	async setCwd(value: string | null): Promise<void> {
		if (agentMode.server) return;

		const trimmed = value?.trim() || undefined;

		// No chat yet - buffer for the first chat the user creates.
		if (!this.host.activeConversation) {
			this.pendingCwd = trimmed ?? null;

			return;
		}

		const id = this.host.activeConversation.id;

		this.host.applyConversationUpdate(id, {
			cwd: trimmed
		});

		await DatabaseService.updateConversation(id, {
			cwd: trimmed
		});

		this.pendingCwd = null;
	}

	// Working Directory

	/**
	 * Sets the reasoning effort for the active conversation.
	 * If no conversation exists, stores the global default.
	 * @param effort - The effort level ('default' | 'off' | 'low' | 'medium' | 'high' | 'max')
	 */
	async setReasoningEffort(effort: ReasoningEffort): Promise<void> {
		if (agentMode.server) return;

		if (!this.host.activeConversation) {
			this.pendingReasoningEffort = effort;
			saveReasoningEffortDefault(effort);

			return;
		}

		this.host.applyConversationUpdate(this.host.activeConversation.id, {
			reasoningEffort: effort
		});

		await DatabaseService.updateConversation(this.host.activeConversation.id, {
			reasoningEffort: effort
		});
	}

	// Reasoning Effort

	async toggleCategory(source: ToolSource): Promise<void> {
		await this.guardToolChange(() => this.applyToggleCategory(source));
	}

	async toggleGroup(group: ToolGroup): Promise<void> {
		if (group.serverId) {
			await this.toggleServerTools(group.serverId, group.source);
		} else {
			await this.toggleCategory(group.source);
		}
	}

	/** Toggle a tool group with an id; the source defaults to MCP, as in `isServerToolsEnabled`. */
	async toggleServerTools(serverId: string, source: ToolSource = ToolSource.MCP): Promise<void> {
		await this.toggleTool(toolsStore.getGroupKey(source, serverId));
	}

	async toggleTool(key: string): Promise<void> {
		await this.guardToolChange(() => this.applyToggleTool(key));
	}

	private async applyToggleCategory(source: ToolSource): Promise<void> {
		const conv: DatabaseConversation | null = this.host.activeConversation;

		if (!conv) {
			toolsStore.toggleCategory(source);

			return;
		}

		const next = buildDisabledToolCategories(conv);

		if (next.has(source)) next.delete(source);
		else next.add(source);

		await this.persistDisabledToolCategories(next);
	}

	private async applyToggleTool(key: string): Promise<void> {
		const conv: DatabaseConversation | null = this.host.activeConversation;

		if (!conv) {
			toolsStore.toggleTool(key);

			return;
		}

		const next = buildDisabledTools(conv);

		if (next.has(key)) next.delete(key);
		else next.add(key);

		await this.persistDisabledTools(next);
	}

	/**
	 * Tools go at the start of the context: once the model has answered, changing them makes the
	 * next message process the whole conversation again, so the change waits for the user's yes.
	 */
	private async guardToolChange(apply: () => Promise<void>): Promise<void> {
		if (agentMode.server) return;

		const conv = this.host.activeConversation;
		const messages = this.host.activeMessages;
		const accepted =
			this.toolChangeAccepted?.conversationId === conv?.id &&
			this.toolChangeAccepted?.messageCount === messages.length;
		const hasStarted = messages.some((message) => message.role === MessageRole.ASSISTANT);

		if (!conv || !hasStarted || accepted) return apply();

		this.pendingToolChanges = [...this.pendingToolChanges, apply];
	}

	private async persistDisabledToolCategories(disabled: Set<ToolSource>): Promise<void> {
		const conv = this.host.activeConversation;

		if (!conv) return;

		const disabledToolCategories = disabled.size ? [...disabled] : undefined;

		this.host.applyConversationUpdate(conv.id, { disabledToolCategories });

		await DatabaseService.updateConversation(conv.id, { disabledToolCategories });
	}

	private async persistDisabledTools(disabled: Set<string>): Promise<void> {
		const conv = this.host.activeConversation;

		if (!conv) return;

		const disabledTools = disabled.size ? [...disabled] : undefined;

		this.host.applyConversationUpdate(conv.id, { disabledTools });

		await DatabaseService.updateConversation(conv.id, { disabledTools });
	}
}
