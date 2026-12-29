/**
 * huggingFace - the Hugging Face account Llama Chat is signed in with
 *
 * The account, its sign-in and the upload of a trace live in @ggml-org/llama-huggingface;
 * this file says who the app is. The sign-in is in the share dialog, and the Hub's MCP server uses
 * it too when it has no sign-in of its own.
 */

import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { HfAccount } from '@ggml-org/llama-huggingface/svelte';
import { HUGGING_FACE_ENABLED } from '#lib/constants/app.constants.ts';
import {
	HUGGING_FACE_CLIENT_NAME,
	HUGGING_FACE_DEFAULT_DATASET_NAME,
	HUGGING_FACE_LOGO_URL,
	HUGGING_FACE_POPUP_CLOSE_GRACE_MS,
	HUGGING_FACE_SCOPES,
	HUGGING_FACE_SHARE_SCOPE,
	HUGGING_FACE_SIGN_IN_TEXT
} from '#lib/constants/huggingface-account.constants.ts';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { STORAGE_APP_NAME } from '#lib/constants/storage.constants.ts';
import { ToolSource } from '#lib/enums/index.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
import { withBase } from '#lib/utils/base-path.ts';
import { parseMcpServerSettings } from '#lib/utils/index.ts';
import { toast } from 'svelte-sonner';

export const huggingFace = new HfAccount({
	callbackUrl: () => `${window.location.origin}${withBase('/')}`,
	clientName: HUGGING_FACE_CLIENT_NAME,
	defaultDatasetName: HUGGING_FACE_DEFAULT_DATASET_NAME,
	logoUrl: HUGGING_FACE_LOGO_URL,
	scopes: HUGGING_FACE_SCOPES,
	shareScope: HUGGING_FACE_SHARE_SCOPE,
	storagePrefix: STORAGE_APP_NAME
});

let signOutListeners: (() => Promise<void>)[] = [];

/**
 * Hear the user sign out of Hugging Face, to end what else is signed in with it. Returns the
 * function that stops. An account signed out because the Hub refused its token is not heard.
 */
export function onHuggingFaceSignOut(listener: () => Promise<void>): () => void {
	signOutListeners.push(listener);

	return () => {
		signOutListeners = signOutListeners.filter((other) => other !== listener);
	};
}

/** Signs out of Hugging Face as a whole: the account, and what listens for it. */
export async function signOutOfHuggingFace(): Promise<void> {
	huggingFace.signOut();

	await Promise.all(signOutListeners.map((listener) => listener()));
}

/** Whether the Search Hugging Face models setting is on. */
export function isHuggingFaceModelSearchOn(): boolean {
	return Boolean(settingsStore.getConfig(SETTINGS_KEYS.SEARCH_HUGGING_FACE_MODELS));
}

/**
 * Whether Llama Chat reads from the Hugging Face Hub API: model details and avatars, and
 * Discover. The Search Hugging Face models setting turns it on, and so does the Hub's MCP server
 * while it is added and on, and MCP is on.
 */
export function isHuggingFaceHubOn(): boolean {
	return (
		isHuggingFaceModelSearchOn() ||
		(toolsStore.isSourceEnabled(ToolSource.MCP) &&
			savedHubServers().some((server) => server.enabled))
	);
}

// asked for every model avatar: the saved servers are parsed once per change
let hubServerSettings: unknown;
let hubServers: MCPServerSettingsEntry[] = [];

function savedHubServers(): MCPServerSettingsEntry[] {
	const raw = settingsStore.config[SETTINGS_KEYS.MCP_SERVERS];

	if (raw !== hubServerSettings) {
		hubServerSettings = raw;
		hubServers = parseMcpServerSettings(raw).filter((server) => isHuggingFaceMcpUrl(server.url));
	}

	return hubServers;
}

const { CLOSE_WINDOW, FAILED, SIGNED_IN } = HUGGING_FACE_SIGN_IN_TEXT;

/** Finishes a sign-in when this page load is Hugging Face sending the browser back. */
async function completeSignIn(): Promise<void> {
	const outcome = await huggingFace.completeSignInFromLocation();

	if (!outcome?.result) return;

	const { result } = outcome;

	if (outcome.closeWindow) {
		window.close();

		// a browser may keep a window its script did not open in this document: say so
		setTimeout(() => {
			if (result.ok) toast.success(`${SIGNED_IN} ${CLOSE_WINDOW}`);
			else toast.error(`${result.error ?? FAILED} ${CLOSE_WINDOW}`);
		}, HUGGING_FACE_POPUP_CLOSE_GRACE_MS);

		return;
	}

	if (result.ok) toast.success(SIGNED_IN);
	else toast.error(result.error ?? FAILED);
}

/**
 * Run once when the app starts: finishes a sign-in this page load brings back, and looks up
 * who a remembered sign-in belongs to. Without either, no request leaves the browser. A build
 * without sharing does neither.
 */
export function startHuggingFace(): void {
	if (!HUGGING_FACE_ENABLED) return;

	void completeSignIn();
	void huggingFace.restoreSession();
}
