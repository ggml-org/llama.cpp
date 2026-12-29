<script lang="ts">
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Loader2 } from '@lucide/svelte';
	import { KeyValuePairs } from '#lib/components/app/index.ts';
	import { CLI_FLAGS, HEADERS } from '#lib/constants/index.ts';
	import { UrlProtocol } from '#lib/enums/index.ts';
	import { REDACTED_HEADERS } from '#lib/extensions/mcp/client.ts';
	import { MCP_SERVER_URL_PLACEHOLDER } from '#lib/extensions/mcp/constants/index.ts';
	import { McpAuthMode } from '#lib/extensions/mcp/enums.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { KeyValuePair } from '#lib/types/index.ts';
	import { parseHeadersToArray, serializeHeaders } from '#lib/utils/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		url: string;
		headers: string;
		name?: string;
		onNameChange?: (name: string) => void;
		/** Shown in the empty display name field, e.g. the current automatic label. */
		namePlaceholder?: string;
		useProxy?: boolean;
		onUrlChange: (url: string) => void;
		onHeadersChange: (headers: string) => void;
		onUseProxyChange?: (useProxy: boolean) => void;
		urlError?: string | null;
		id?: string;
		/**
		 * "Wants Authorization" is the user's *intent* to add a Bearer token
		 * (separate from `hasAuthorization` which reflects what's already in
		 * the headers). Bindable so a parent - e.g. the recommendation cards
		 * on the "Add MCP server" dialog - can flip the switch on when the
		 * picked server ships a `needsAuthorization: true` flag.
		 */
		wantsAuthorization?: boolean;
		/**
		 * Marks the "Authorization" field as required. Locks the toggle so the
		 * user can't dismiss it, and visually marks the field with a red
		 * asterisk. The parent is expected to gate its submit affordance on
		 * the bearer token actually being filled. Used by the "Add MCP server"
		 * dialog for recommendations whose `needsAuthorization` flag is true.
		 */
		required?: boolean;
		/** The authentication in use: OAuth, or a bearer token once one is typed. */
		authMode?: McpAuthMode;
		/** Set where both ways to sign in are offered in one box: told which one a typed token makes it. */
		onAuthModeChange?: (mode: McpAuthMode) => void;
		/**
		 * Whether the server is signed in to at all. Only read with `onAuthModeChange`: off hides
		 * the sign-in box, on shows it.
		 */
		authEnabled?: boolean;
		onAuthEnabledChange?: (enabled: boolean) => void;
		/** Set while the URL is checked for whether it needs signing in. */
		authChecking?: boolean;
		/** The OAuth sign-in, at the top of the sign-in box, above the token field. */
		oauthSignIn?: Snippet;
		/** Leaves the OAuth sign-in out, e.g. until the URL is valid: the token field stands alone. */
		oauthHidden?: boolean;
		/** Hides the token field: the OAuth sign-in is under way or done, so no token is asked for. */
		tokenHidden?: boolean;
	}

	let {
		authChecking = false,
		authEnabled = false,
		authMode,
		headers,
		id = 'server',
		name = '',
		namePlaceholder = 'Name the server reports',
		oauthHidden = false,
		oauthSignIn,
		onAuthEnabledChange,
		onAuthModeChange,
		onHeadersChange,
		onNameChange,
		onUrlChange,
		onUseProxyChange,
		required = false,
		tokenHidden = false,
		url,
		urlError = null,
		useProxy = false,
		wantsAuthorization = $bindable(false)
	}: Props = $props();

	let isWebSocket = $derived(
		url.toLowerCase().startsWith(UrlProtocol.WEBSOCKET) ||
			url.toLowerCase().startsWith(UrlProtocol.WEBSOCKET_SECURE)
	);

	let headerPairs = $derived<KeyValuePair[]>(parseHeadersToArray(headers));

	// Heuristic: this dedicated UI only owns Authorization headers that already
	// carry a Bearer scheme. Anything else (e.g. Basic, raw tokens) stays in the
	// KV section so the user can still edit those values verbatim.
	const matchesAuthorizationKey = (key: string): boolean =>
		REDACTED_HEADERS.has(key.trim().toLowerCase());

	const isBearerScheme = (value: string): boolean =>
		value.trim().toLowerCase().startsWith(HEADERS.BEARER.toLowerCase());

	const ownedByBearerUi = (p: KeyValuePair): boolean =>
		matchesAuthorizationKey(p.key) && isBearerScheme(p.value);

	let hasAuthorization = $derived(headerPairs.some(ownedByBearerUi));

	let showAuthorization = $derived(hasAuthorization || wantsAuthorization);

	let urlInput: HTMLInputElement | null = $state(null);
	let bearerInput: HTMLInputElement | null = $state(null);

	$effect(() => {
		urlInput?.focus();
	});

	$effect(() => {
		if (wantsAuthorization && bearerInput) {
			bearerInput.focus();
		}
	});

	/** Puts the caret in the token field, e.g. once the OAuth sign-in did not work out. */
	export function focusToken() {
		bearerInput?.focus();
	}

	let bearerToken = $derived.by(() => {
		const auth = headerPairs.find(ownedByBearerUi);

		if (!auth) return '';

		return auth.value.trim().slice(HEADERS.BEARER.length).trim();
	});

	$effect(() => {
		if (!headers.trim()) {
			wantsAuthorization = false;
		}
	});

	function updateHeaderPairs(newPairs: KeyValuePair[]) {
		headerPairs = newPairs;
		onHeadersChange(serializeHeaders(newPairs));
	}

	// The dedicated UI owns the Authorization slot end-to-end when the user
	// engages it: any prior Authorization row (Bearer or otherwise) is replaced
	// by exactly one { Authorization: "Bearer <token>" } entry. JSON's last-key
	// behavior would otherwise pick one arbitrarily, so we strip first.
	function updateBearerToken(token: string) {
		const filtered = headerPairs.filter((p) => !matchesAuthorizationKey(p.key));
		const trimmed = token.trim();

		if (trimmed) {
			filtered.push({ key: HEADERS.AUTHORIZATION, value: `${HEADERS.BEARER}${trimmed}` });
		}

		updateHeaderPairs(filtered);
	}

	function setUseAuthorization(checked: boolean) {
		wantsAuthorization = checked;

		if (!checked) {
			// Only drop the entry this UI owns; a non-Bearer Authorization row
			// authored in the KV section must survive a toggle off untouched.
			const filtered = headerPairs.filter((p) => !ownedByBearerUi(p));

			updateHeaderPairs(filtered);
		}
	}
</script>

<div class="grid gap-2">
	<div class="mb-4">
		<label class="mb-2 block text-label-sm select-none" for="server-url-{id}">
			URL <span class="text-destructive">*</span>
		</label>

		<Input
			bind:ref={urlInput}
			class={urlError ? 'border-destructive' : ''}
			id="server-url-{id}"
			oninput={(e) => onUrlChange(e.currentTarget.value)}
			placeholder={MCP_SERVER_URL_PLACEHOLDER}
			type="url"
			value={url}
		/>

		{#if urlError}
			<p class="mt-1.5 text-caption text-destructive">{urlError}</p>
		{/if}
	</div>

	<div class="mb-4">
		<label class="mb-2 block text-label-sm select-none" for="server-name-{id}">
			Display name
		</label>

		<Input
			id="server-name-{id}"
			oninput={(e) => onNameChange?.(e.currentTarget.value)}
			placeholder={namePlaceholder}
			type="text"
			value={name}
		/>
	</div>

	{#if onAuthModeChange}
		<!-- signing in is off unless the server requires it, which locks it on -->
		<div class="flex flex-col gap-3">
			<label class="flex cursor-pointer items-center gap-2 select-none">
				<Switch
					checked={authEnabled}
					disabled={required}
					id="use-authentication-{id}"
					onCheckedChange={(checked) => onAuthEnabledChange?.(checked)}
				/>

				<span class="text-caption text-muted-foreground">
					Authentication{#if required}
						<span class="text-destructive">*</span>{/if}
				</span>

				{#if authChecking}
					<Loader2 class="size-icon-xs animate-spin text-muted-foreground" />
				{:else if required}
					<span class="text-caption text-muted-foreground">This server requires signing in.</span>
				{/if}
			</label>

			{#if authEnabled}
				<!-- both ways to sign in, in one box: the OAuth sign-in, or a token typed below it -->
				<div class="flex flex-col gap-3 rounded-xl bg-muted/50 p-3">
					{#if !oauthHidden}
						{@render oauthSignIn?.()}
					{/if}

					{#if !tokenHidden}
						{#if oauthSignIn && !oauthHidden}
							<div class="flex items-center gap-3 text-caption text-muted-foreground">
								<span class="h-px flex-1 bg-border"></span>
								or
								<span class="h-px flex-1 bg-border"></span>
							</div>
						{/if}

						<div class="relative">
							<Input
								bind:ref={bearerInput}
								aria-label="Bearer token"
								autocomplete="off"
								class="pl-16"
								id="bearer-token-{id}"
								oninput={(e) => {
									updateBearerToken(e.currentTarget.value);
									// a typed token is the sign-in; emptied, the OAuth one is again
									onAuthModeChange?.(
										e.currentTarget.value.trim() ? McpAuthMode.BEARER : McpAuthMode.OAUTH
									);
								}}
								placeholder="Paste token here"
								type="password"
								value={bearerToken}
							/>

							<span
								class="pointer-events-none absolute inset-y-0 left-3 flex items-center text-label text-foreground"
							>
								Bearer
							</span>
						</div>
					{/if}
				</div>
			{/if}
		</div>
	{:else}
		{#if authMode !== McpAuthMode.OAUTH}
			<label class="flex items-center gap-2 cursor-pointer select-none">
				<Switch
					checked={showAuthorization}
					disabled={required}
					id="use-authorization-{id}"
					onCheckedChange={setUseAuthorization}
				/>

				<span class="text-caption text-muted-foreground">
					Authentication{#if required}
						<span class="text-destructive">*</span>{/if}
				</span>
			</label>

			{#if showAuthorization}
				<div class="relative mt-2">
					<Input
						bind:ref={bearerInput}
						autocomplete="off"
						class="pl-16"
						id="bearer-token-{id}"
						oninput={(e) => updateBearerToken(e.currentTarget.value)}
						placeholder="Paste token here"
						type="password"
						value={bearerToken}
					/>

					<span
						class="pointer-events-none absolute inset-y-0 left-3 flex items-center text-label text-foreground"
					>
						Bearer
					</span>
				</div>
			{/if}
		{/if}
	{/if}

	<KeyValuePairs
		addButtonLabel="Add"
		class="mt-3"
		emptyMessage="No custom headers configured."
		keyPlaceholder="Header name"
		onPairsChange={(pairs) => {
			const auth = headerPairs.find(ownedByBearerUi);

			updateHeaderPairs(auth ? [...pairs, auth] : pairs);
		}}
		pairs={headerPairs.filter((p) => !ownedByBearerUi(p))}
		sectionLabel="Custom Headers"
		sectionLabelOptional
		valuePlaceholder="Value"
	/>

	{#if !isWebSocket && onUseProxyChange}
		<label
			class={[
				'mt-3 flex items-start gap-2',
				mcpStore.isProxyAvailable && 'cursor-pointer',
				!mcpStore.isProxyAvailable && 'opacity-80'
			]}
		>
			<Switch
				checked={useProxy}
				class="mt-1"
				disabled={!mcpStore.isProxyAvailable}
				id="use-proxy-{id}"
				onCheckedChange={(checked) => onUseProxyChange?.(checked)}
			/>

			<span>
				<span class="text-caption text-muted-foreground">Use llama-server proxy</span>

				<br />

				{#if !mcpStore.isProxyAvailable}
					<span class="inline-flex gap-0.75 text-caption text-muted-foreground/60"
						>(Run <pre>llama-server</pre>
						with
						<pre>{CLI_FLAGS.MCP_PROXY}</pre>
						flag)</span
					>
				{/if}
			</span>
		</label>
	{/if}
</div>
