/**
 * What the client takes from the app it runs in, set once with configureMcp()
 * before the first connection. Every field has a default, so tests and
 * headless use need no setup.
 */

import { MCP_CLIENT_DEFAULTS } from './constants.js';
import type { Implementation } from './types.js';

/** A CORS proxy that fetches a server's URL for the page, such as llama-server's /cors-proxy. */
export interface McpProxy {
	/** Headers for the proxy itself, e.g. its API key. */
	headers: () => Record<string, string>;
	/** The prefix the proxy forwards a request header to the server under. */
	headerPrefix: string;
	/** The proxy's path, to recognize a request already addressed to it. */
	path: string;
	/** The proxy URL that fetches `target`. */
	url: (target: string) => URL;
}

export interface McpOptions {
	/** Who the client says it is, unless a connection names itself. */
	clientInfo: Implementation;
	/** Log each transport step to the console. */
	debug: boolean;
	oauth: {
		/** The name the client registers under, shown on the authorization page. */
		clientName: string;
		/** The page the authorization server sends the browser back to, before the callback marker. */
		returnUrl: () => string;
		/** The localStorage key the servers' OAuth state is kept under. */
		storageKey: string;
	};
	/** The proxy a server config can ask for with `useProxy`. */
	proxy?: McpProxy;
}

const DEFAULT_OPTIONS: McpOptions = {
	clientInfo: MCP_CLIENT_DEFAULTS.clientInfo,
	debug: false,
	oauth: {
		clientName: MCP_CLIENT_DEFAULTS.clientInfo.name,
		returnUrl: () => new URL('/', window.location.origin).href,
		storageKey: `${MCP_CLIENT_DEFAULTS.clientInfo.name}.oauth`
	}
};

let options: McpOptions = DEFAULT_OPTIONS;

/** Set what the client takes from the app. Fields left out keep their defaults. */
export function configureMcp(next: Partial<McpOptions>): void {
	options = { ...DEFAULT_OPTIONS, ...next, oauth: { ...DEFAULT_OPTIONS.oauth, ...next.oauth } };
}

export function mcpOptions(): McpOptions {
	return options;
}

type SignInListener = (serverId: string, required: boolean) => void;

const signInListeners = new Set<SignInListener>();

/** Be told when a server needs a sign-in, and when it no longer does. Returns the unsubscribe. */
export function watchSignInRequired(listener: SignInListener): () => void {
	signInListeners.add(listener);

	return () => void signInListeners.delete(listener);
}

export function notifySignInRequired(serverId: string, required: boolean): void {
	for (const listener of signInListeners) listener(serverId, required);
}

/** The configured proxy; a server config that asks for one fails without it. */
export function mcpProxy(): McpProxy {
	if (!options.proxy) throw new Error('This MCP client has no CORS proxy configured');

	return options.proxy;
}
