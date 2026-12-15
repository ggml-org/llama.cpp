import type { ToolCall } from '@ggml-org/llama-harness';
import { agentPairing } from '#lib/stores/agent-pairing.svelte.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import { serverUrl } from '#lib/utils/server-config.ts';

export interface SessionMetadata {
	auto_compact?: boolean;
	id: string;
	head: string;
	title: string;
	updated: number;
	archived: boolean;
	model: string;
	seq: number;
	status: string;
}

export interface SessionRecord {
	id: string;
	parent: string;
	seq: number;
	timestamp: number;
	synthetic: boolean;
	message: {
		compaction_kept?: number;
		role: DatabaseMessage['role'];
		content?: string | { text?: string; image_url?: { url: string } }[];
		tool_calls?: ToolCall[];
		tool_call_id?: string;
		reasoning_content?: string;
	};
}

export interface SessionPermission {
	id: string;
	tool_call: ToolCall;
}

export interface SessionInboxItem {
	id: number;
	delivery: string;
	message: SessionRecord['message'];
}

export type SessionEvent =
	| { type: 'message'; data: SessionRecord & { inbox_id?: number } }
	| {
			type: 'snapshot';
			data: {
				metadata: SessionMetadata;
				partial: {
					text?: string;
					reasoning?: string;
					tool?: { tool_call: ToolCall; content?: string };
				};
				permission: SessionPermission | null;
				inbox: SessionInboxItem[];
			};
	  }
	| { type: 'permission'; data: SessionPermission }
	| { type: 'permission_answered'; data: { id: string } }
	| { type: 'inbox_added' | 'inbox_updated'; data: SessionInboxItem }
	| { type: 'inbox_cancelled'; data: { id: number } }
	| { type: 'text' | 'reasoning'; data: { delta: string } }
	| { type: 'tool_call' | 'tool_update'; data: { tool_call: ToolCall; content?: string } }
	| { type: 'error' | 'input_error'; data: { message: string } }
	| { type: 'done'; data: { reason: string } };

export interface SessionListener {
	list(sessions: SessionMetadata[]): void;
	update(meta: SessionMetadata): void;
	remove(id: string): void;
	event(event: SessionEvent): void;
	disconnected(): void;
}

export class ServerAgent {
	private active = '';
	private delay = 500;
	private generation = 0;
	private nextId = 0;
	private pending = new Map<
		number,
		{ resolve: (value: unknown) => void; reject: (error: Error) => void }
	>();
	private retry?: ReturnType<typeof setTimeout>;
	private seq = 0;
	private ws?: WebSocket;

	close() {
		this.generation++;
		clearTimeout(this.retry);
		const ws = this.ws;

		this.ws = undefined;
		ws?.close();
		for (const request of this.pending.values())
			request.reject(new Error('Agent connection closed'));
		this.pending.clear();
	}

	async connect() {
		this.close();
		const generation = this.generation;

		try {
			if (!(await agentPairing.check()) || generation !== this.generation) return;
		} catch {
			if (generation === this.generation) this.reconnect();

			return;
		}
		const url = new URL(serverUrl('/agent/ws'), window.location.href);

		url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
		const ws = new WebSocket(url);

		this.ws = ws;
		await new Promise<void>((resolve, reject) => {
			const timeout = setTimeout(() => ws.close(), 10000);

			ws.onopen = () => {
				clearTimeout(timeout);
				resolve();
			};
			ws.onmessage = ({ data }) => {
				if (this.ws !== ws) return;

				const msg = JSON.parse(data);
				const request = this.pending.get(msg.id);

				if (request) {
					this.pending.delete(msg.id);

					if (msg.error) request.reject(new Error(msg.error.message));
					else request.resolve(msg.result);
				} else if (msg.method === 'session.updated') this.listener.update(msg.params);
				else if (msg.method === 'session.deleted') {
					if (this.active === msg.params.session) this.active = '';

					this.listener.remove(msg.params.session);
				} else if (msg.method === 'session.event' && msg.params.session === this.active) {
					const event: SessionEvent = msg.params;

					if (event.type === 'message') {
						if (event.data.seq <= this.seq) return;

						this.seq = event.data.seq;
					}

					this.listener.event(event);
				}
			};
			ws.onclose = () => {
				clearTimeout(timeout);
				const error = new Error('Agent connection closed');

				reject(error);

				if (this.ws !== ws) return;

				this.close();
				this.listener.disconnected();
				this.reconnect();
			};
		});

		if (this.ws !== ws) return;

		const sessions = await this.request<SessionMetadata[]>('list');

		if (this.ws !== ws) return;

		this.delay = 500;
		this.listener.list(sessions);

		if (this.active) {
			if (sessions.some((s) => s.id === this.active))
				await this.request('subscribe', { session: this.active, since: this.seq });
			else {
				const id = this.active;

				this.active = '';
				this.listener.remove(id);
			}
		}
	}

	constructor(private listener: SessionListener) {}

	async request<T = void>(method: string, params: Record<string, unknown> = {}): Promise<T> {
		const ws = this.ws;

		if (!ws || ws.readyState !== WebSocket.OPEN)
			throw new Error('Agent disconnected. Reconnecting...');

		const id = ++this.nextId;

		ws.send(JSON.stringify({ id, method: `session.${method}`, params }));

		return new Promise<T>((resolve, reject) =>
			this.pending.set(id, { reject, resolve: (value) => resolve(value as T) })
		);
	}

	async select(session: string) {
		const previous = this.active;

		this.active = session;
		this.seq = 0;

		if (previous && this.ws?.readyState === WebSocket.OPEN)
			void this.request('unsubscribe', { session: previous }).catch(() => {});

		if (session) await this.request('subscribe', { session, since: 0 });
	}

	private reconnect() {
		this.retry = setTimeout(() => void this.connect().catch(() => {}), this.delay);
		this.delay = Math.min(this.delay * 2, 10000);
	}
}
