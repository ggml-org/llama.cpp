import { chatActivityStore } from './chat/activity.svelte.ts';
import { AttachmentType, MessageRole, MessageType } from '#lib/enums/index.ts';
import {
	ServerAgent,
	type SessionEvent,
	type SessionInboxItem,
	type SessionMetadata,
	type SessionPermission,
	type SessionRecord
} from '#lib/services/server-agent.ts';
import { filterByLeafNodeId } from '#lib/utils/branching.ts';
import { SvelteMap } from 'svelte/reactivity';
import { toast } from 'svelte-sonner';

function conversation(meta: SessionMetadata): DatabaseConversation {
	return {
		archived: meta.archived,
		autoCompact: meta.auto_compact ?? true,
		currNode: meta.head || null,
		id: meta.id,
		lastModified: meta.updated,
		name: meta.title
	};
}

function message(session: string, record: SessionRecord, model: string): DatabaseMessage {
	const { message: item } = record;
	const content = item.content ?? '';
	const parts = Array.isArray(content) ? content : [];

	return {
		children: [],
		content: typeof content === 'string' ? content : parts.map((p) => p.text ?? '').join(''),
		convId: session,
		extra: parts.flatMap((part, i) =>
			part.image_url
				? [{ base64Url: part.image_url.url, name: `image-${i}`, type: AttachmentType.IMAGE }]
				: []
		),
		id: record.id,
		isSynthetic: record.synthetic,
		kept: item.compaction_kept,
		model: item.role === MessageRole.ASSISTANT ? model : undefined,
		parent: record.parent || null,
		reasoningContent: item.reasoning_content,
		role: item.role,
		timestamp: record.timestamp,
		toolCallId: item.tool_call_id,
		toolCalls: item.tool_calls ? JSON.stringify(item.tool_calls) : undefined,
		type:
			item.compaction_kept !== undefined
				? MessageType.COMPACTION
				: item.role === MessageRole.SYSTEM
					? MessageType.SYSTEM
					: MessageType.TEXT
	};
}

export class ServerSessions {
	active = $state<DatabaseConversation | null>(null);
	client = new ServerAgent(this);
	connected = $state(false);
	conversations = $state<DatabaseConversation[]>([]);
	inbox = $state<SessionInboxItem[]>([]);
	messages = $state<DatabaseMessage[]>([]);
	model = $state('');
	permission = $state<SessionPermission | null>(null);
	toolId = $state<string | null>(null);
	private models = new SvelteMap<string, string>();
	private partial = false;
	private records = new SvelteMap<string, DatabaseMessage>();
	private replaying = false;

	async answer(option: string) {
		const pending = this.permission;

		if (!pending || !this.active) return;

		try {
			await this.client.request('permission', { id: pending.id, option, session: this.active.id });

			if (this.permission === pending) this.permission = null;
		} catch (error) {
			toast.error(String(error));
		}
	}

	async changeDelivery(item: number, delivery?: string) {
		if (!this.active) return;

		try {
			await this.client.request(delivery ? 'inbox.update' : 'inbox.cancel', {
				delivery,
				item,
				session: this.active.id
			});
		} catch (error) {
			toast.error(String(error));
		}
	}

	clear() {
		void this.client.select('');
		this.model = '';
		this.active = null;
		this.messages = [];
		this.records.clear();
		this.permission = null;
		this.inbox = [];
		this.toolId = null;
		this.partial = false;
		this.replaying = false;
	}

	async create(title: string, model: string, system: string) {
		const meta = await this.client.request<SessionMetadata>('create', { model, system, title });

		this.update(meta);
		await this.select(meta.id);

		return meta.id;
	}

	disconnected() {
		this.connected = false;
		this.replaying = true;
	}

	event(event: SessionEvent) {
		const active = this.active;

		if (!active) return;

		switch (event.type) {
			case 'snapshot': {
				const { inbox, metadata, partial, permission } = event.data;

				this.update(metadata);
				this.replaying = false;
				this.renderBranch();
				this.permission = permission;
				this.inbox = inbox;
				this.toolId = partial.tool?.tool_call.id ?? null;

				if (partial.text || partial.reasoning) {
					const row = this.stream(MessageRole.ASSISTANT);

					row.content = partial.text ?? '';
					row.reasoningContent = partial.reasoning;
				}

				if (partial.tool?.content)
					this.stream(MessageRole.TOOL, this.toolId ?? undefined).content = partial.tool.content;

				break;
			}
			case 'message': {
				const record = event.data;
				const row = message(active.id, record, this.model);

				if (row.parent) this.records.get(row.parent)?.children.push(row.id);

				this.records.set(row.id, row);

				if (this.replaying) break;

				this.discardPartial();
				this.permission = null;
				this.toolId = null;
				this.inbox = this.inbox.filter((item) => item.id !== record.inbox_id);

				if (active.currNode === row.parent) this.messages.push(row);
				else
					this.messages = filterByLeafNodeId(
						[...this.records.values()],
						row.id
					) as DatabaseMessage[];

				active.currNode = row.id;

				break;
			}
			case 'text':
				this.stream(MessageRole.ASSISTANT).content += event.data.delta;

				break;
			case 'reasoning': {
				const row = this.stream(MessageRole.ASSISTANT);

				row.reasoningContent = (row.reasoningContent ?? '') + event.data.delta;

				break;
			}
			case 'tool_call':
				this.toolId = event.data.tool_call.id;

				break;
			case 'tool_update':
				this.permission = null;
				this.stream(MessageRole.TOOL, event.data.tool_call.id).content = event.data.content ?? '';

				break;
			case 'permission':
				this.permission = event.data;

				break;
			case 'permission_answered':
				if (this.permission?.id === event.data.id) this.permission = null;

				break;
			case 'inbox_added':
				this.inbox.push(event.data);

				break;
			case 'inbox_updated':
				this.inbox = this.inbox.map((item) =>
					item.id === event.data.id ? { ...item, ...event.data } : item
				);

				break;
			case 'inbox_cancelled':
				this.inbox = this.inbox.filter((item) => item.id !== event.data.id);

				break;
			case 'input_error':
				toast.error(event.data.message);

				break;
			case 'error':
			case 'done':
				if (event.type === 'error') toast.error(event.data.message);

				this.discardPartial();
				this.permission = null;
				this.toolId = null;
				chatActivityStore.localEnded(active.id);

				break;
		}
	}

	history(id: string) {
		return this.active?.id === id ? [...this.records.values()] : [];
	}

	list(sessions: SessionMetadata[]) {
		this.connected = true;
		this.models = new SvelteMap(sessions.map((s) => [s.id, s.model]));
		for (const previous of this.conversations) chatActivityStore.localEnded(previous.id);
		for (const s of sessions) if (s.status === 'running') chatActivityStore.markLocal(s.id);
		this.conversations = sessions.map(conversation);
	}

	remove(id: string) {
		this.models.delete(id);
		this.conversations = this.conversations.filter((c) => c.id !== id);
		chatActivityStore.localEnded(id);

		if (this.active?.id === id) this.clear();
	}

	async select(id: string) {
		if (this.active?.id === id) return true;

		this.clear();
		this.active = this.conversations.find((c) => c.id === id) ?? null;

		if (!this.active) return false;

		this.model = this.models.get(id) ?? '';
		this.replaying = true;
		await this.client.select(id);

		return true;
	}

	update(meta: SessionMetadata) {
		this.models.set(meta.id, meta.model);
		const item = conversation(meta);

		this.conversations = [item, ...this.conversations.filter((c) => c.id !== meta.id)].sort(
			(a, b) => b.lastModified - a.lastModified
		);

		if (meta.status === 'running') chatActivityStore.markLocal(meta.id);
		else chatActivityStore.localEnded(meta.id);

		if (this.active?.id === meta.id) {
			const changed = this.active.currNode !== item.currNode;

			this.active = item;
			this.model = meta.model;

			if (changed && !this.replaying) this.renderBranch();
		}
	}

	private discardPartial() {
		if (this.partial) this.messages.pop();

		this.partial = false;
	}

	private renderBranch() {
		this.messages = filterByLeafNodeId(
			[...this.records.values()],
			this.active?.currNode ?? ''
		) as DatabaseMessage[];
		this.partial = false;
	}

	private stream(role: MessageRole, toolCallId?: string) {
		const active = this.active!;

		if (!this.partial) {
			this.messages.push({
				children: [],
				content: '',
				convId: active.id,
				id: `live-${active.id}`,
				model: this.model,
				parent: active.currNode,
				role,
				timestamp: Date.now(),
				toolCallId,
				type: MessageType.TEXT
			});
			this.partial = true;
		}

		return this.messages[this.messages.length - 1];
	}
}

export const serverSessions = new ServerSessions();
