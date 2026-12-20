import { CONFIG_LOCALSTORAGE_KEY } from '#lib/constants/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { validateApiKey } from '#lib/utils/api-key-validation.ts';
import { beforeEach, describe, expect, it } from 'vitest';

/** Answers with `status`, or with `withoutKey` to a request that carries no key. */
function fakeFetch(status: number, capture: { auth?: string | null } = {}, withoutKey = status) {
	return (async (_url: RequestInfo | URL, init?: RequestInit) => {
		const auth = (init?.headers as Record<string, string>)?.['Authorization'] ?? null;
		const answer = auth ? status : withoutKey;

		// the first request is the one the stored key goes out with
		if (!('auth' in capture)) capture.auth = auth;

		return new Response(answer === 200 ? '{}' : 'Unauthorized', { status: answer });
	}) as typeof globalThis.fetch;
}

const is401 = (err: unknown) =>
	typeof err === 'object' && err !== null && 'status' in err && err.status === 401;

describe('api key validation surfaces the splash', () => {
	beforeEach(() => {
		localStorage.removeItem(CONFIG_LOCALSTORAGE_KEY);
		settingsStore.initialize();
		serverStore.asksForApiKey = null;
	});

	it('keyed server, no stored key: throws 401 so the splash shows (onboarding)', async () => {
		await expect(validateApiKey(fakeFetch(401))).rejects.toSatisfy(is401);
		expect(serverStore.asksForApiKey).toBe(true);
	});

	it('keyed server, wrong stored key: throws 401 so the splash shows', async () => {
		settingsStore.updateConfig('apiKey', 'wrong-key');
		await expect(validateApiKey(fakeFetch(401))).rejects.toSatisfy(is401);
	});

	it('open server, no stored key: passes silently', async () => {
		await expect(validateApiKey(fakeFetch(200))).resolves.toBeUndefined();
		expect(serverStore.asksForApiKey).toBe(false);
	});

	it('valid stored key: passes and sends the bearer header', async () => {
		settingsStore.updateConfig('apiKey', 'sk-good');
		const capture: { auth?: string | null } = {};

		await expect(validateApiKey(fakeFetch(200, capture))).resolves.toBeUndefined();
		expect(capture.auth).toBe('Bearer sk-good');
		expect(serverStore.asksForApiKey).toBe(false);
	});

	it('keyed server, valid stored key: tells the settings the server asks for one', async () => {
		settingsStore.updateConfig('apiKey', 'sk-good');

		await expect(validateApiKey(fakeFetch(200, {}, 401))).resolves.toBeUndefined();
		expect(serverStore.asksForApiKey).toBe(true);
	});
});
