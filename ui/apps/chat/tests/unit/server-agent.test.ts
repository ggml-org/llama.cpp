import { MessageRole } from '#lib/enums/index.ts';
import { ServerSessions } from '#lib/stores/server-sessions.svelte.ts';
import { afterEach, expect, it, vi } from 'vitest';

class Socket {
	static current: Socket;
	onclose?: () => void;
	onmessage?: (e: { data: string }) => void;
	onopen?: () => void;
	static OPEN = 1;
	readyState = 1;
	sent: { id: number; method: string; params: Record<string, unknown> }[] = [];
	close() {
		this.readyState = 3;
		this.onclose?.();
	}
	constructor() {
		Socket.current = this;
	}
	receive(data: unknown) {
		this.onmessage?.({ data: JSON.stringify(data) });
	}
	reply(result: unknown) {
		this.receive({ id: this.sent.at(-1)?.id, result });
	}
	send(data: string) {
		this.sent.push(JSON.parse(data));
	}
}

afterEach(() => {
	vi.useRealTimers();
	vi.unstubAllGlobals();
});

it('resumes after the last stored record and replaces partial text with the snapshot', async () => {
	vi.useFakeTimers();
	vi.stubGlobal('window', { location: { href: 'https://example.org/' } });
	vi.stubGlobal('WebSocket', Socket);
	vi.stubGlobal('fetch', async () => ({ json: async () => ({ authenticated: true }), ok: true }));
	const store = new ServerSessions();
	const meta = {
		archived: false,
		head: '1',
		id: 'a',
		model: 'test',
		seq: 1,
		status: 'running',
		title: 'Chat',
		updated: 1
	};
	const record = {
		id: '1',
		message: { content: 'first', role: MessageRole.ASSISTANT },
		parent: '',
		seq: 1,
		synthetic: false,
		timestamp: 1
	};
	const connection = store.client.connect();

	await vi.advanceTimersByTimeAsync(0);
	const socket = Socket.current;

	socket.onopen?.();
	await Promise.resolve();
	socket.reply([meta]);
	await connection;
	const selection = store.select('a');

	socket.reply(meta);
	await selection;
	store.event({ data: { delta: 'before snapshot' }, type: 'text' });
	socket.receive({
		method: 'session.event',
		params: { data: record, session: 'a', type: 'message' }
	});
	const snapshot = { inbox: [], metadata: meta, partial: { text: 'pending' }, permission: null };

	store.event({ data: snapshot, type: 'snapshot' });
	expect(store.messages[0].model).toBe('test');
	const pending = store.client.request('cancel', { session: 'a' });

	socket.close();
	await expect(pending).rejects.toThrow('closed');
	await vi.advanceTimersByTimeAsync(500);
	const next = Socket.current;

	next.onopen?.();
	await Promise.resolve();
	next.reply([meta]);
	await vi.advanceTimersByTimeAsync(0);
	expect(next.sent.at(-1)).toMatchObject({
		method: 'session.subscribe',
		params: { session: 'a', since: 1 }
	});
	next.reply(meta);
	next.receive({
		method: 'session.event',
		params: {
			data: { ...snapshot, partial: { text: 'continued' } },
			session: 'a',
			type: 'snapshot'
		}
	});
	next.receive({
		method: 'session.event',
		params: { data: { delta: 'other' }, session: 'b', type: 'text' }
	});
	expect(store.messages.map((m) => m.content)).toEqual(['first', 'continued']);
	next.receive({ method: 'session.deleted', params: { session: 'a' } });
	expect(store.active).toBeNull();
	expect(store.messages).toEqual([]);
	store.client.close();
});
