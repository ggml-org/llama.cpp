import { serverUrl } from './server-config';
import { error } from '@sveltejs/kit';
import { HEADERS } from '#lib/constants/index.ts';
import { MimeTypeApplication } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { browser } from '$app/env';

const HTTP_UNAUTHORIZED_STATUSES: readonly number[] = [401, 403];

/**
 * Validates API key by making a request to the server props endpoint
 * Throws SvelteKit errors for authentication failures or server issues
 */
export async function validateApiKey(fetch: typeof globalThis.fetch): Promise<void> {
	if (!browser) {
		return;
	}

	const apiKey = settingsStore.config.apiKey;

	try {
		const headers: Record<string, string> = {
			[HEADERS.CONTENT_TYPE]: MimeTypeApplication.JSON
		};

		// Probe /props even without a stored key: on a server started with
		// --api-key the unauthenticated request returns 401 and surfaces the
		// API key splash, which is the onboarding path for entering the key.
		if (apiKey) {
			headers[HEADERS.AUTHORIZATION] = `${HEADERS.BEARER}${apiKey}`;
		}

		const response = await fetch(serverUrl('/props'), { headers });

		if (!response.ok) {
			if (HTTP_UNAUTHORIZED_STATUSES.includes(response.status)) {
				serverStore.asksForApiKey = true;

				throw error(401, 'Access denied');
			}

			console.warn(`Server responded with status ${response.status} during API key validation`);

			return;
		}

		if (!apiKey) {
			serverStore.asksForApiKey = false;
		} else if (serverStore.asksForApiKey === null) {
			// the stored key got in; whether the server needs one at all takes a request without it, once
			const open = await fetch(serverUrl('/props'), {
				headers: { [HEADERS.CONTENT_TYPE]: MimeTypeApplication.JSON }
			});

			serverStore.asksForApiKey = HTTP_UNAUTHORIZED_STATUSES.includes(open.status);
		}
	} catch (err) {
		// If it's already a SvelteKit error, re-throw it
		if (err && typeof err === 'object' && 'status' in err) {
			throw err;
		}

		// Network or other errors
		console.warn('Cannot connect to server for API key validation:', err);
	}
}
