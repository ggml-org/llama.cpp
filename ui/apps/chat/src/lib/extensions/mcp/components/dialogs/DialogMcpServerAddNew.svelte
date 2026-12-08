<script lang="ts">
	import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
	import { HfLogo } from '@ggml-org/llama-huggingface/svelte';
	import { ModelOrgAvatar } from '@ggml-org/llama-ui/models';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { Loader2, LogIn, ShieldCheck } from '@lucide/svelte';
	import { ActionIconCopyToClipboard } from '#lib/components/app/index.ts';
	import {
		DISMISSED_MCP_STDIO_HOW_TO_LOCALSTORAGE_KEY,
		DISMISSED_RECOMMENDED_MCP_SERVERS_LOCALSTORAGE_KEY,
		HEADERS,
		HUGGING_FACE_ENABLED,
		MCP_SERVER_ID_PREFIX
	} from '#lib/constants/index.ts';
	import { BooleanString } from '#lib/enums/index.ts';
	import {
		McpAuthRequirement,
		mcpOAuthRedirectUrl,
		probeMcpAuth,
		REDACTED_HEADERS
	} from '#lib/extensions/mcp/client.ts';
	import { McpServerCardCompact, McpServerForm } from '#lib/extensions/mcp/components/index.ts';
	import McpLlamaServerHowTo from '#lib/extensions/mcp/components/McpLlamaServerHowTo.svelte';
	import { RECOMMENDED_MCP_SERVERS } from '#lib/extensions/mcp/constants/index.ts';
	import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
	import { huggingFaceAccountCanSignIn } from '#lib/extensions/mcp/hf-account.ts';
	import { llamaServerMcpServers } from '#lib/extensions/mcp/llama-server.ts';
	import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import { enableAllToolsForServer } from '#lib/extensions/mcp/tools.ts';
	import { deviceStore, huggingFace } from '#lib/stores/index.ts';
	import {
		canonicalizeServerUrl,
		parseHeadersToArray,
		serializeHeaders,
		uuid
	} from '#lib/utils/index.ts';
	import { browser } from '$app/env';

	interface Props {
		open: boolean;
		onOpenChange?: (open: boolean) => void;
	}

	let { onOpenChange, open = $bindable() }: Props = $props();

	let newServerUrl = $state('');
	let newServerName = $state('');
	let nameAutoFilled = $state('');
	let nameTouched = $state(false);

	let previewRun = 0;

	function handleNameChange(value: string) {
		newServerName = value;
		nameTouched = true;
	}
	let newServerHeaders = $state('');
	let newServerUseProxy = $state(false);

	let newServerWantsAuthorization = $state(false);

	// one way to authenticate at a time: OAuth sign-in, or a bearer token, which typing one picks
	let authMode = $state<'oauth' | 'bearer'>('oauth');
	let form = $state<McpServerForm | null>(null);

	/** What the URL said when asked without credentials: signing in required, optional, or not known. */
	let authProbe = $state<McpAuthRequirement>(McpAuthRequirement.UNKNOWN);
	let isCheckingAuth = $state(false);
	// off until the server requires it; a switch the user flipped stays as they left it
	let authEnabled = $state(false);
	let authTouched = $state(false);

	/** Drops the bearer token the form put in the headers. */
	function stripBearerHeaders() {
		newServerHeaders = serializeHeaders(
			parseHeadersToArray(newServerHeaders).filter(
				(pair) => !REDACTED_HEADERS.has(pair.key.trim().toLowerCase())
			)
		);
	}

	function setAuthEnabled(enabled: boolean) {
		authTouched = true;
		authEnabled = enabled;

		if (!enabled) {
			stripBearerHeaders();
			newServerWantsAuthorization = false;
		} else if (authMode === 'bearer') {
			newServerWantsAuthorization = true;
		}
	}

	function selectAuthMode(mode: 'oauth' | 'bearer') {
		authMode = mode;

		if (mode === 'oauth') {
			// a bearer token left in the headers would be sent next to the OAuth sign-in
			stripBearerHeaders();
			newServerWantsAuthorization = false;
		} else {
			newServerWantsAuthorization = true;
		}
	}

	// the id the server is saved under, made before the save so a sign-in done here is kept under it
	let newServerId = $state(uuid() ?? `${MCP_SERVER_ID_PREFIX}-${Date.now()}`);

	const SIGN_IN_POPUP_NAME = 'llama-mcp-sign-in';
	/** How long the URL stays unchanged before it is asked whether it requires signing in. */
	const AUTH_PROBE_DEBOUNCE_MS = 600;
	const SIGN_IN_POPUP_FEATURES = 'popup,width=520,height=720';

	// the Hub's MCP server signs in with the Hugging Face account; any other server with OAuth
	let usesHuggingFaceAccount = $derived(
		HUGGING_FACE_ENABLED && isHuggingFaceMcpUrl(newServerUrl.trim())
	);
	let isSignedInNew = $derived(
		usesHuggingFaceAccount
			? huggingFaceAccountCanSignIn()
			: mcpOAuthFlow.isSignedIn({ id: newServerId, url: newServerUrl.trim() })
	);
	let isSigningInNew = $derived(
		usesHuggingFaceAccount ? huggingFace.isSigningInWithHf : mcpOAuthFlow.isSigningIn(newServerId)
	);
	let signInError = $derived(
		usesHuggingFaceAccount ? huggingFace.oauthError : mcpOAuthFlow.errorFor(newServerId)
	);

	// a sign-in that did not work out leaves the token as the way in: the caret goes to its field
	$effect(() => {
		if (signInError && !isSigningInNew) form?.focusToken();
	});

	// a server that registers no apps by itself (GitHub, for one) needs the client ID of an app the user registered
	let clientIdNew = $state('');
	let clientSecretNew = $state('');
	let needsClientIdNew = $derived(mcpOAuthFlow.needsClientId(newServerId));
	let redirectUrlNew = $derived(mcpOAuthRedirectUrl());
	const appOrigin = browser ? window.location.origin : '';
	let issuerHostNew = $derived(
		mcpOAuthFlow.issuerHost({ id: newServerId, url: newServerUrl.trim() })
	);
	let isGitHubNew = $derived.by(() => {
		try {
			const host = new URL(newServerUrl.trim()).hostname.toLowerCase();

			return (
				host === 'github.com' || host.endsWith('.github.com') || host.endsWith('githubcopilot.com')
			);
		} catch {
			return false;
		}
	});

	function saveClientAndSignIn() {
		if (!clientIdNew.trim()) return;

		mcpOAuthFlow.useClient(
			{ id: newServerId, url: newServerUrl.trim(), useProxy: newServerUseProxy },
			{ clientId: clientIdNew, clientSecret: clientSecretNew }
		);
		clientSecretNew = '';
		signInNewServer();
	}

	function signInNewServer() {
		// the popup opens in the click itself: a browser blocks one opened after an await
		const popup = window.open('', SIGN_IN_POPUP_NAME, SIGN_IN_POPUP_FEATURES);

		// a token typed before would be sent next to the sign-in
		selectAuthMode('oauth');

		if (usesHuggingFaceAccount) {
			void huggingFace.signInWithHuggingFace(popup);

			return;
		}

		void mcpOAuthFlow.signIn(
			{ id: newServerId, url: newServerUrl.trim(), useProxy: newServerUseProxy },
			popup
		);
	}

	let selectedRecommendationId = $derived.by(() => {
		const url = newServerUrl.trim();

		if (!url) return null;

		const targetCanonical = canonicalizeServerUrl(url);

		return (
			RECOMMENDED_MCP_SERVERS.find((rec) => canonicalizeServerUrl(rec.url) === targetCanonical)
				?.id ?? null
		);
	});
	let selectedRecommendation = $derived(
		selectedRecommendationId
			? (RECOMMENDED_MCP_SERVERS.find((rec) => rec.id === selectedRecommendationId) ?? null)
			: null
	);
	let authRequired = $derived(
		(selectedRecommendation?.needsAuthorization ?? false) ||
			authProbe === McpAuthRequirement.REQUIRED
	);

	// a server that requires signing in turns the switch on and locks it; otherwise it follows the user
	$effect(() => {
		if (authRequired) authEnabled = true;
		else if (!authTouched) authEnabled = false;
	});

	let bearerTokenFilled = $derived.by(() => {
		const pairs = parseHeadersToArray(newServerHeaders);
		const bearerPrefix = HEADERS.BEARER.toLowerCase();
		const bearer = pairs.find(
			(p) =>
				REDACTED_HEADERS.has(p.key.trim().toLowerCase()) &&
				p.value.trim().toLowerCase().startsWith(bearerPrefix)
		);

		if (!bearer) return false;

		return bearer.value.trim().slice(bearerPrefix.length).trim().length > 0;
	});

	let newServerUrlError = $derived.by(() => {
		if (!newServerUrl.trim()) return 'URL is required';

		try {
			new URL(newServerUrl);

			return null;
		} catch {
			return 'Invalid URL format';
		}
	});
	// asks the URL, without credentials, whether it requires signing in
	$effect(() => {
		const url = newServerUrl.trim();
		const useProxy = newServerUseProxy;

		authProbe = McpAuthRequirement.UNKNOWN;
		isCheckingAuth = false;

		if (!open || newServerUrlError || !url) return;

		const controller = new AbortController();
		const timer = setTimeout(async () => {
			isCheckingAuth = true;

			const requirement = await probeMcpAuth(url, {
				proxyAvailable: mcpStore.isProxyAvailable,
				signal: controller.signal,
				useProxy
			});

			if (controller.signal.aborted) return;

			authProbe = requirement;
			isCheckingAuth = false;
		}, AUTH_PROBE_DEBOUNCE_MS);

		return () => {
			clearTimeout(timer);
			controller.abort();
		};
	});

	let newServerHeaderPairsValid = $derived(
		parseHeadersToArray(newServerHeaders).every((p) => p.key.trim() && p.value.trim())
	);
	let canSave = $derived(
		!newServerUrlError &&
			newServerHeaderPairsValid &&
			(!authRequired || authMode === 'oauth' || bearerTokenFilled)
	);

	// Backward-compatible read: older versions stored a JSON array of dismissed ids.
	function readRecommendationsDismissed(): boolean {
		if (!browser) return false;

		const raw = localStorage.getItem(DISMISSED_RECOMMENDED_MCP_SERVERS_LOCALSTORAGE_KEY);

		if (!raw) return false;

		if (raw === BooleanString.TRUE) return true;

		if (raw === BooleanString.FALSE) return false;

		try {
			const parsed = JSON.parse(raw);

			return Array.isArray(parsed) && parsed.length > 0;
		} catch {
			return false;
		}
	}

	function writeRecommendationsDismissed(dismissed: boolean) {
		recommendationsDismissed = dismissed;

		if (browser) {
			localStorage.setItem(
				DISMISSED_RECOMMENDED_MCP_SERVERS_LOCALSTORAGE_KEY,
				dismissed ? BooleanString.TRUE : BooleanString.FALSE
			);
		}
	}

	let recommendationsDismissed = $state<boolean>(readRecommendationsDismissed());

	// how to add a local (stdio) server through llama-server: not needed once it runs some, and
	// gone for good once dismissed
	let stdioHowToDismissed = $state(
		browser &&
			localStorage.getItem(DISMISSED_MCP_STDIO_HOW_TO_LOCALSTORAGE_KEY) === BooleanString.TRUE
	);
	let showStdioHowTo = $derived(!stdioHowToDismissed && llamaServerMcpServers().length === 0);

	function dismissStdioHowTo() {
		stdioHowToDismissed = true;

		if (browser)
			localStorage.setItem(DISMISSED_MCP_STDIO_HOW_TO_LOCALSTORAGE_KEY, BooleanString.TRUE);
	}

	// Read-only once a recommendation is picked: switch is disabled, so we keep
	// the Authorization field in sync with the requirement.
	$effect(() => {
		if (authRequired && authMode === 'bearer') {
			newServerWantsAuthorization = true;
		}
	});

	// Debounced preview handshake: once the URL is valid and stable, fetch the
	// server-reported name to prefill the display name field. A manual edit
	// freezes the autofill for good, and failures stay silent.
	$effect(() => {
		const url = newServerUrl.trim();
		const headers = newServerHeaders.trim();
		const useProxy = newServerUseProxy;

		if (!open || newServerUrlError || !url) return;

		const run = ++previewRun;
		// One throwaway id per run: concurrent previews (URL typed, then the
		// bearer token pasted) would poison each other's shared health state.
		const previewId = `${MCP_SERVER_ID_PREFIX}-preview-${run}`;
		const timer = setTimeout(async () => {
			await mcpStore.runHealthCheck({
				enabled: false,
				headers: headers || undefined,
				id: previewId,
				url,
				useProxy
			});

			const state = mcpStore.getHealthCheckState(previewId);

			mcpStore.clearHealthCheck(previewId);

			if (run !== previewRun) return;

			if (state.status !== HealthCheckStatus.SUCCESS) return;

			const autoName = state.serverInfo?.title || state.serverInfo?.name || '';

			if (autoName && !nameTouched) {
				newServerName = autoName;
				nameAutoFilled = autoName;
			}
		}, 600);

		return () => clearTimeout(timer);
	});

	let hasSelection = $derived(selectedRecommendationId !== null);

	let unconfiguredRecommendations = $derived.by(() => {
		const configuredCanonicals = new Set(
			mcpStore.getServers().map((s) => canonicalizeServerUrl(s.url))
		);

		return RECOMMENDED_MCP_SERVERS.filter(
			(rec) => !configuredCanonicals.has(canonicalizeServerUrl(rec.url))
		);
	});

	let recommendationsToShow = $derived(recommendationsDismissed ? [] : unconfiguredRecommendations);

	function handleRecommendationClick(recommendedId: string) {
		const recommendation = RECOMMENDED_MCP_SERVERS.find((rec) => rec.id === recommendedId);

		if (!recommendation) return;

		newServerUrl = recommendation.url;
		newServerHeaders = '';
		newServerWantsAuthorization = recommendation.needsAuthorization ?? false;
	}

	function handleDismissAll() {
		writeRecommendationsDismissed(true);
	}

	function handleOpenChange(value: boolean) {
		if (!value) {
			newServerUrl = '';
			newServerName = '';
			nameAutoFilled = '';
			nameTouched = false;
			previewRun++;
			newServerHeaders = '';
			newServerUseProxy = false;
			newServerWantsAuthorization = false;
			authMode = 'oauth';
			authEnabled = false;
			authTouched = false;
			newServerId = uuid() ?? `${MCP_SERVER_ID_PREFIX}-${Date.now()}`;
			clientIdNew = '';
			clientSecretNew = '';
		}

		open = value;
		onOpenChange?.(value);
	}

	function saveNewServer() {
		if (!canSave) return;

		const server = mcpStore.addServer({
			// A name equal to the autofilled server-reported one is not a
			// customization: keep following the automatic label.
			displayName:
				newServerName.trim() && newServerName.trim() !== nameAutoFilled.trim()
					? newServerName.trim()
					: undefined,
			enabled: true,
			headers: newServerHeaders.trim() || undefined,
			id: newServerId,
			url: newServerUrl.trim(),
			useProxy: newServerUseProxy
		});

		handleOpenChange(false);

		// connect now, as switching an MCP server on does, so its tools are on offer right away
		void mcpStore.runHealthCheck(server, true).then(() => enableAllToolsForServer(server.id));
	}

	function handleSubmit(event: SubmitEvent) {
		event.preventDefault();
		saveNewServer();
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content
		class="max-w-2xl! p-4"
		onOpenAutoFocus={(event) => deviceStore.isMobile && event.preventDefault()}
	>
		<Dialog.Header>
			<Dialog.Title class="select-none">Add MCP server</Dialog.Title>
		</Dialog.Header>

		{#if recommendationsToShow.length > 0}
			<div class="space-y-3 pt-2">
				<div class="flex items-center justify-between gap-3">
					<h3 class="text-label">Recommended</h3>

					<Button class="text-muted-foreground" onclick={handleDismissAll} size="sm" variant="ghost"
						>Dismiss</Button
					>
				</div>

				<div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
					{#each recommendationsToShow as recommendation (recommendation.id)}
						<McpServerCardCompact
							dimmed={hasSelection && selectedRecommendationId !== recommendation.id}
							onClick={() => handleRecommendationClick(recommendation.id)}
							selected={selectedRecommendationId === recommendation.id}
							server={recommendation}
						/>
					{/each}
				</div>
			</div>
		{/if}

		<form class="contents" onsubmit={handleSubmit}>
			<div class="space-y-4 py-4">
				<McpServerForm
					bind:this={form}
					bind:wantsAuthorization={newServerWantsAuthorization}
					authChecking={isCheckingAuth}
					{authEnabled}
					{authMode}
					headers={newServerHeaders}
					id="new-server"
					name={newServerName}
					oauthHidden={!!newServerUrlError}
					onAuthEnabledChange={setAuthEnabled}
					onAuthModeChange={selectAuthMode}
					onHeadersChange={(v) => (newServerHeaders = v)}
					onNameChange={handleNameChange}
					onUrlChange={(v) => (newServerUrl = v)}
					onUseProxyChange={(v) => (newServerUseProxy = v)}
					required={authRequired}
					tokenHidden={!newServerUrlError && (isSignedInNew || isSigningInNew)}
					url={newServerUrl}
					urlError={newServerUrl ? newServerUrlError : null}
					useProxy={newServerUseProxy}
				>
					{#snippet oauthSignIn()}
						{#if !newServerUrlError}
							<div class="flex flex-col gap-2">
								{#if isSigningInNew}
									<p class="flex items-center gap-2 text-caption text-muted-foreground">
										<Loader2 class="size-icon-md shrink-0 animate-spin" />

										Finish signing in in the window that opened.
									</p>
								{:else if needsClientIdNew}
									<div class="grid w-full gap-3">
										<div class="grid gap-1.5 text-caption text-muted-foreground">
											<p>
												{issuerHostNew ?? 'This server'} does not register apps by itself. Register an
												OAuth app once, then enter its client ID here.
											</p>

											{#if isGitHubNew}
												<div
													class="grid gap-3 rounded-xl border border-border/60 bg-background p-4 text-foreground"
												>
													<p class="text-label">Register a new OAuth app</p>

													<a
														class="w-fit text-caption text-primary underline underline-offset-2"
														href="https://github.com/settings/developers"
														rel="noopener noreferrer"
														target="_blank"
													>
														Open GitHub developer settings, then OAuth Apps, New OAuth App
													</a>

													<div class="grid gap-1">
														<span class="text-caption font-medium">Application name</span>

														<div
															class="rounded-md border border-border/60 bg-muted/40 px-3 py-1.5 text-body-sm"
														>
															Llama Chat
														</div>
													</div>

													<div class="grid gap-1">
														<span class="text-caption font-medium">Homepage URL</span>

														<div
															class="flex items-center gap-1 rounded-md border border-border/60 bg-muted/40 py-1 pr-1 pl-3"
														>
															<code class="min-w-0 flex-1 truncate text-caption">{appOrigin}</code>

															<ActionIconCopyToClipboard
																ariaLabel="Copy the homepage URL"
																text={appOrigin}
															/>
														</div>
													</div>

													<div class="grid gap-1">
														<span class="text-caption font-medium">Authorization callback URL</span>

														<div
															class="flex items-center gap-1 rounded-md border border-border/60 bg-muted/40 py-1 pr-1 pl-3"
														>
															<code class="min-w-0 flex-1 truncate text-caption"
																>{redirectUrlNew}</code
															>

															<ActionIconCopyToClipboard
																ariaLabel="Copy the callback URL"
																text={redirectUrlNew}
															/>
														</div>
													</div>

													<p class="text-caption text-muted-foreground">
														Keep Enable Device Flow off, then click Register application.
													</p>
												</div>

												<p class="text-caption">
													On the new app's page, copy its Client ID below, and its client secret if
													you generate one.
												</p>
											{:else}
												<ol class="flex list-decimal flex-col gap-1 pl-5">
													<li>Register a new OAuth app with the server's provider.</li>

													<li>Set its callback (redirect) URL to the redirect URL below.</li>
												</ol>
											{/if}

											<p>Want to skip OAuth? Paste a personal access token below instead.</p>
										</div>

										{#if !isGitHubNew}
											<div class="flex items-center gap-1 rounded bg-background px-2 py-1">
												<code class="min-w-0 flex-1 truncate text-caption">{redirectUrlNew}</code>

												<ActionIconCopyToClipboard
													ariaLabel="Copy the redirect URL"
													text={redirectUrlNew}
												/>
											</div>
										{/if}

										<div class="grid gap-1">
											<Label class="text-caption" for="new-server-client-id">Client ID</Label>

											<Input
												bind:value={clientIdNew}
												autocomplete="off"
												id="new-server-client-id"
												onkeydown={(event) => {
													if (event.key !== 'Enter') return;

													event.preventDefault();
													saveClientAndSignIn();
												}}
												required
											/>
										</div>

										<div class="grid gap-1">
											<Label class="text-caption" for="new-server-client-secret">
												Client secret (if it has one)
											</Label>

											<Input
												bind:value={clientSecretNew}
												autocomplete="off"
												id="new-server-client-secret"
												type="password"
											/>
										</div>

										<Button
											class="justify-self-start"
											disabled={!clientIdNew.trim()}
											size="sm"
											type="submit"
										>
											<LogIn class="size-icon-md" />

											Save and sign in
										</Button>
									</div>
								{:else if isSignedInNew && usesHuggingFaceAccount && huggingFace.user}
									<!-- whose account the server will use: its picture and name -->
									<div class="flex items-center gap-2 text-body-sm">
										<ModelOrgAvatar org={huggingFace.user.name} size="size-6" />

										<span class="min-w-0 flex-1 truncate">
											Signed in as <span class="font-medium">{huggingFace.user.name}</span>
										</span>
									</div>

									<p class="text-caption text-muted-foreground">This server uses your account.</p>
								{:else if isSignedInNew}
									<p class="flex items-center gap-2 text-caption text-muted-foreground">
										<ShieldCheck class="size-icon-md shrink-0" />

										{usesHuggingFaceAccount
											? 'Signed in with Hugging Face. This server uses your account.'
											: 'Signed in. The server is saved with its sign-in.'}
									</p>
								{:else}
									<Button onclick={signInNewServer} type="button" variant="outline">
										{#if usesHuggingFaceAccount}
											<HfLogo />
										{:else}
											<LogIn class="size-icon-md" />
										{/if}

										{usesHuggingFaceAccount ? 'Sign in with Hugging Face' : 'Sign in'}
									</Button>

									{#if signInError}
										<p class="text-caption text-destructive">{signInError}</p>
									{:else}
										<p class="text-caption text-muted-foreground">
											Sign in before adding, so the server connects with your account.
										</p>
									{/if}
								{/if}
							</div>
						{/if}
					{/snippet}
				</McpServerForm>

				{#if showStdioHowTo}
					<McpLlamaServerHowTo onDismiss={dismissStdioHowTo} />
				{/if}
			</div>

			<Dialog.Footer>
				<Button onclick={() => handleOpenChange(false)} size="sm" variant="outline">Cancel</Button>

				<Button aria-label="Save" disabled={!canSave} size="sm" type="submit" variant="default">
					Add
				</Button>
			</Dialog.Footer>
		</form>
	</Dialog.Content>
</Dialog.Root>
